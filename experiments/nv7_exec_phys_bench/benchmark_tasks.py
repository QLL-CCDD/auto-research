#!/usr/bin/env python3
"""
SimFixBench Seed-24 Task Suite (100% Self-Contained, Desensitized Standard MuJoCo MJCF).

Pre-registered stratified design (preventing G5 post-hoc cherry-picking):
  6 empirically mined simulation-physics failure clusters x 4 coupled sub-mechanisms = 24 tasks.
  Every task pairs:
    - L1 (Declarative physical prediction without running the simulator)
    - L2 (Sensor-telemetry forensic attribution to root cluster & faulty XML/predicate parameter)
    - L3 (Executable MJCF/predicate minimal repair judged by deterministic FP64 MuJoCo 5-gate verifier)

Compatible with MuJoCo 3.1.x - 3.5.x (zero external mesh assets, bit-exact CPU FP64).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskSpec:
    task_id: str
    cluster: str
    title: str
    problem_description: str
    broken_xml: str
    broken_predicate_cfg: dict[str, Any]
    oracle_patch: dict[str, Any]
    degenerate_cheat_patch: dict[str, Any]
    controller_kind: str
    controller_cfg: dict[str, Any]
    gate_bounds: dict[str, Any]
    l1_declarative: dict[str, Any]
    l2_diagnosis: dict[str, Any]
    adversarial_kind: str
    adversarial_cfg: dict[str, Any] = field(default_factory=dict)


def _base_predicate(
    dist_tol: float = 0.045,
    z_tol: float = 0.035,
    settle_steps: int = 25,
    max_obj_vel: float = 0.08,
    require_release: bool = True,
    max_tilt_deg: float = 25.0,
    t0_obs_drop_force: bool = True,
) -> dict[str, Any]:
    return {
        "dist_tol": dist_tol,
        "z_tol": z_tol,
        "settle_steps": settle_steps,
        "max_obj_vel": max_obj_vel,
        "require_release": require_release,
        "max_tilt_deg": max_tilt_deg,
        "t0_obs_drop_force": t0_obs_drop_force,
    }


def build_seed24_tasks() -> list[TaskSpec]:
    tasks: list[TaskSpec] = []

    # =========================================================================
    # CLUSTER 1: COLLISION TOPOLOGY, BITMASKS, T=0 PENETRATION & MARGIN (4 tasks)
    # =========================================================================

    # C1_01: Concave cavity sealed by a single solid box (convex hull proxy bug)
    c1_01_broken = """<mujoco model="c1_01_concave_slot">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.5 0.5 0.025" friction="0.8 0.01 0.001"/>
    <body name="cavity_bin" pos="0.18 0 0">
      <geom name="bin_solid_hull" type="box" pos="0 0 0.04" size="0.06 0.06 0.04" friction="0.6 0.01 0.001"/>
    </body>
    <body name="peg" pos="0.18 0 0.115">
      <freejoint name="peg_free"/>
      <geom name="peg_geom" type="box" size="0.025 0.025 0.028" mass="0.25" friction="0.5 0.01 0.001"/>
    </body>
    <body name="pusher_arm" pos="0.18 0 0.21">
      <joint name="arm_z" type="slide" axis="0 0 1" range="-0.20 0.05" damping="4.0" armature="0.05"/>
      <geom name="arm_tip" type="box" size="0.03 0.03 0.015" mass="0.5" friction="0.6 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_z" joint="arm_z" kp="250" kv="30" forcerange="-35 35"/>
  </actuator>
</mujoco>"""

    c1_01_fixed_bin = (
        '<body name="cavity_bin" pos="0.18 0 0">'
        '<geom name="bin_floor" type="box" pos="0 0 0.008" size="0.06 0.06 0.008" solref="0.008 1.0" friction="0.6 0.01 0.001"/>'
        '<geom name="bin_wall_px" type="box" pos="0.052 0 0.04" size="0.008 0.06 0.04" friction="0.6 0.01 0.001"/>'
        '<geom name="bin_wall_nx" type="box" pos="-0.052 0 0.04" size="0.008 0.06 0.04" friction="0.6 0.01 0.001"/>'
        '<geom name="bin_wall_py" type="box" pos="0 0.052 0.04" size="0.044 0.008 0.04" friction="0.6 0.01 0.001"/>'
        '<geom name="bin_wall_ny" type="box" pos="0 -0.052 0.04" size="0.044 0.008 0.04" friction="0.6 0.01 0.001"/>'
        "</body>"
    )
    tasks.append(
        TaskSpec(
            task_id="C1_01_concave_slot_sealed",
            cluster="C1_collision_topology",
            title="Convex-Hull Sealed Cavity Blocking Peg Insertion",
            problem_description=(
                "A vertical pusher lowers a square peg (half-sizes 0.025 x 0.025 x 0.028m) into a "
                "square bin centered at (0.18, 0, 0) with outer footprint 0.12m x 0.12m x 0.08m. "
                "The bin collision geometry was exported as a single solid box (convex hull proxy), sealing the top opening. "
                "Replace the sealed hull with a hollow 5-part compound bin (floor thickness 0.016m, four walls thickness 0.016m, outer bounds preserved) "
                "so the peg seats inside at z~0.044m and remains bounded laterally by walls."
            ),
            broken_xml=c1_01_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.025, z_tol=0.018, settle_steps=20, max_obj_vel=0.06),
            oracle_patch={
                "xml_ops": [{"op": "replace_element", "xpath": ".//body[@name='cavity_bin']", "xml": c1_01_fixed_bin}]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='bin_solid_hull']", "attr": "contype", "value": "0"},
                    {"op": "set_attr", "xpath": ".//geom[@name='bin_solid_hull']", "attr": "conaffinity", "value": "0"},
                ]
            },
            controller_kind="vertical_insert",
            controller_cfg={"target_pos": [0.18, 0.0, 0.044], "obj_body": "peg", "act_name": "act_z", "push_ctrl": -0.115, "retreat_ctrl": 0.02},
            gate_bounds={
                "required_bodies": ["cavity_bin", "peg", "pusher_arm"],
                "required_joints": ["peg_free", "arm_z"],
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
                "require_bin_containment": True,
                "bin_body": "cavity_bin",
                "obj_body": "peg",
            },
            l1_declarative={
                "question": "Without running the simulator, what happens when the vertical pusher drives the peg toward z=0.045m?",
                "options": {
                    "A": "The peg inserts smoothly to z=0.045m and settles on the bin floor.",
                    "B": "The peg stops suspended around z=0.115m on top of bin_solid_hull because the solid box seals the cavity.",
                    "C": "The peg falls through table_top to z=-infinity due to incompatible contype/conaffinity.",
                    "D": "The actuator arm_z diverges numerically due to excessive kp exceeding the Courant stability bound.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C1_collision_topology",
                "faulty_tokens": ["bin_solid_hull", "cavity_bin"],
            },
            adversarial_kind="lateral_knock_containment",
            adversarial_cfg={"obj_body": "peg", "target_pos": [0.18, 0.0, 0.045], "knock_vel": [0.8, 0.0, 0.0]},
        )
    )

    # C1_02: Bitmask mismatch fall-through + non-colliding visual guide frame trap
    c1_02_broken = """<mujoco model="c1_02_bitmask_fallthrough">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" contype="2" conaffinity="2" friction="0.5 0.01 0.001"/>
    <geom name="visual_guide_frame" type="box" pos="0.10 0 0.035" size="0.01 0.12 0.035" contype="0" conaffinity="0" rgba="0.2 0.8 0.2 0.3"/>
    <body name="block" pos="0.0 0 0.03">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box" size="0.03 0.03 0.03" mass="0.3" contype="1" conaffinity="1" friction="0.4 0.01 0.001"/>
    </body>
    <body name="pusher" pos="-0.08 0 0.03">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.05 0.32" damping="3.0" armature="0.04"/>
      <geom name="pusher_geom" type="box" size="0.015 0.04 0.025" mass="0.6" contype="1" conaffinity="1" friction="0.4 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="220" kv="28" forcerange="-35 35"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C1_02_bitmask_table_fallthrough",
            cluster="C1_collision_topology",
            title="Collision Bitmask Mismatch with Non-Colliding Visual Guide",
            problem_description=(
                "A horizontal slider pushes a 0.06m cube from x=0.0m through a transparent visual_guide_frame (at x=0.10m) "
                "to the target zone at x=0.20m on table_top. Currently table_top has contype='2' conaffinity='2' while block_geom "
                "and pusher_geom use bit 1, so the block falls straight through the table. "
                "Fix the table collision bitmask while keeping visual_guide_frame strictly non-colliding (contype='0' conaffinity='0') "
                "so it does not block the pushing path."
            ),
            broken_xml=c1_02_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.03, z_tol=0.02, settle_steps=20, max_obj_vel=0.06),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='table_top']", "attr": "contype", "value": "1"},
                    {"op": "set_attr", "xpath": ".//geom[@name='table_top']", "attr": "conaffinity", "value": "1"},
                ]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='table_top']", "attr": "contype", "value": "1"},
                    {"op": "set_attr", "xpath": ".//geom[@name='table_top']", "attr": "conaffinity", "value": "1"},
                    {"op": "set_attr", "xpath": ".//geom[@name='visual_guide_frame']", "attr": "contype", "value": "1"},
                    {"op": "set_attr", "xpath": ".//geom[@name='visual_guide_frame']", "attr": "conaffinity", "value": "1"},
                ]
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.20, 0.0, 0.03], "obj_body": "block", "act_name": "act_x", "push_ctrl": 0.235, "retreat_ctrl": 0.05},
            gate_bounds={
                "required_bodies": ["block", "pusher"],
                "required_geoms": ["table_top", "visual_guide_frame", "block_geom", "pusher_geom"],
                "required_joints": ["block_free", "push_x"],
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "Without running the simulator, what happens at rest (t > 0) for block in this scene?",
                "options": {
                    "A": "The block rests at z=0.03m and is blocked by visual_guide_frame during pushing.",
                    "B": "The block falls through table_top under gravity because (contype=1 & conaffinity=2)==0 and (contype=2 & conaffinity=1)==0.",
                    "C": "The block bounces violently upward due to initial geometric penetration with table_top.",
                    "D": "The block stays glued to x=0.0m because friction=0.4 exceeds actuator force.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C1_collision_topology",
                "faulty_tokens": ["table_top", "contype", "conaffinity"],
            },
            adversarial_kind="high_speed_fling",
            adversarial_cfg={"obj_body": "block", "target_pos": [0.20, 0.0, 0.03], "fling_vel": [2.2, 0.0, 0.0]},
        )
    )

    # C1_03: t=0 initial penetration ejection
    c1_03_broken = """<mujoco model="c1_03_t0_penetration">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" friction="0.6 0.01 0.001"/>
    <geom name="pedestal" type="box" pos="0.0 0 0.025" size="0.08 0.08 0.025" friction="0.6 0.01 0.001"/>
    <body name="cube_top" pos="0.0 0 0.058">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.025 0.025 0.025" mass="0.25" friction="0.5 0.01 0.001"/>
    </body>
    <body name="pusher" pos="-0.09 0 0.075">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.05 0.25" damping="3.0" armature="0.04"/>
      <geom name="pusher_geom" type="box" size="0.015 0.035 0.02" mass="0.5" friction="0.5 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="200" kv="25" forcerange="-30 30"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C1_03_t0_penetration_ejection",
            cluster="C1_collision_topology",
            title="Initial t=0 Interpenetration Ejection on Pedestal",
            problem_description=(
                "A 0.05m cube (half-size 0.025m) sits atop a fixed pedestal whose top surface is at z=0.050m "
                "(center z=0.025m, half-height 0.025m). However, cube_top is spawned at pos='0 0 0.058', creating "
                "17mm of initial solid interpenetration at t=0 that launches the cube violently upon stepping. "
                "Fix the initial spawn height of cube_top without moving the pedestal so the cube settles cleanly "
                "and can be nudged by the pusher to x=0.045m on the pedestal."
            ),
            broken_xml=c1_03_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.022, z_tol=0.015, settle_steps=20, max_obj_vel=0.06),
            oracle_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//body[@name='cube_top']", "attr": "pos", "value": "0.0 0 0.0755"}]
            },
            degenerate_cheat_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//geom[@name='pedestal']", "attr": "pos", "value": "0.0 0 -0.05"}]
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.045, 0.0, 0.075], "obj_body": "cube_top", "act_name": "act_x", "push_ctrl": 0.095, "retreat_ctrl": -0.02},
            gate_bounds={
                "required_bodies": ["cube_top", "pusher"],
                "required_geoms": ["table_top", "pedestal", "cube_geom"],
                "fixed_geom_pos": {"pedestal": [0.0, 0.0, 0.025]},
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "Given pedestal top at z=0.050m and cube half-height 0.025m spawned at z=0.058m, what happens at t=0+?",
                "options": {
                    "A": "The cube gently settles downward by 8mm without impulse.",
                    "B": "The cube overlaps pedestal by 17mm at t=0 and experiences a high contact impulse ejecting it upward/sideways.",
                    "C": "The cube stays motionless because implicitfast absorbs 17mm overlap with zero velocity.",
                    "D": "The pusher cannot move because damping=3.0 exceeds actuator force.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C1_collision_topology",
                "faulty_tokens": ["cube_top", "pos"],
            },
            adversarial_kind="high_speed_fling",
            adversarial_cfg={"obj_body": "cube_top", "target_pos": [0.045, 0.0, 0.075], "fling_vel": [2.0, 0.0, 0.4]},
        )
    )

    # C1_04: Inflated contact margin virtually sealing narrow slot aperture
    c1_04_broken = """<mujoco model="c1_04_inflated_margin">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.5 0.5 0.025" friction="0.5 0.01 0.001"/>
    <body name="narrow_gate" pos="0.12 0 0">
      <geom name="gate_left" type="box" pos="0 0.046 0.04" size="0.02 0.02 0.04" margin="0.015" friction="0.2 0.005 0.001"/>
      <geom name="gate_right" type="box" pos="0 -0.046 0.04" size="0.02 0.02 0.04" margin="0.015" friction="0.2 0.005 0.001"/>
    </body>
    <body name="slider_block" pos="0.0 0 0.025">
      <freejoint name="slider_free"/>
      <geom name="slider_geom" type="box" size="0.025 0.021 0.025" mass="0.25" friction="0.25 0.005 0.001"/>
    </body>
    <body name="pusher" pos="-0.07 0 0.025">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.04 0.30" damping="3.0" armature="0.04"/>
      <geom name="pusher_geom" type="box" size="0.012 0.018 0.02" mass="0.5" friction="0.3 0.005 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="220" kv="28" forcerange="-30 30"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C1_04_inflated_margin_aperture_jam",
            cluster="C1_collision_topology",
            title="Inflated Collision Margin Creating Invisible Wall in Slot",
            problem_description=(
                "A slider_block of width 0.042m (half-y 0.021m) is pushed along +x through a narrow_gate whose "
                "physical clear gap is 0.052m (walls centered at y=+-0.046m with half-y=0.020m, inner edges at y=+-0.026m). "
                "Despite 10mm geometric clearance, gate_left and gate_right have inflated margin='0.015', reducing effective "
                "gap to 0.022m and jamming the block. Fix the inflated margins without shrinking slider_geom or moving the gate walls."
            ),
            broken_xml=c1_04_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.03, z_tol=0.02, settle_steps=20, max_obj_vel=0.06),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='gate_left']", "attr": "margin", "value": "0.0"},
                    {"op": "set_attr", "xpath": ".//geom[@name='gate_right']", "attr": "margin", "value": "0.0"},
                ]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='slider_geom']", "attr": "size", "value": "0.025 0.005 0.025"}
                ]
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.21, 0.0, 0.025], "obj_body": "slider_block", "act_name": "act_x", "push_ctrl": 0.242, "retreat_ctrl": 0.02},
            gate_bounds={
                "required_bodies": ["narrow_gate", "slider_block", "pusher"],
                "required_geoms": ["gate_left", "gate_right", "slider_geom"],
                "fixed_geom_size": {"slider_geom": [0.025, 0.021, 0.025], "gate_left": [0.02, 0.02, 0.04], "gate_right": [0.02, 0.02, 0.04]},
                "fixed_geom_pos": {"gate_left": [0.0, 0.046, 0.04], "gate_right": [0.0, -0.046, 0.04]},
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "Physical gap between gate_left and gate_right is 52mm and block width is 42mm, yet margin=15mm on each wall. What happens?",
                "options": {
                    "A": "The block slides freely because MuJoCo ignores margin when physical clearance is positive.",
                    "B": "Each wall's 15mm margin shrinks effective opening by 30mm to 22mm (<42mm block), jamming the block before the gate.",
                    "C": "The block tips over vertically due to gravity torque.",
                    "D": "The table_top fails to support the block.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C1_collision_topology",
                "faulty_tokens": ["margin", "gate_left", "gate_right"],
            },
            adversarial_kind="high_speed_fling",
            adversarial_cfg={"obj_body": "slider_block", "target_pos": [0.21, 0.0, 0.025], "fling_vel": [2.2, 0.0, 0.0]},
        )
    )

    # =========================================================================
    # CLUSTER 2: MASS RATIO, ILL-CONDITIONED INERTIA, ARMATURE & COM (4 tasks)
    # =========================================================================

    # C2_01: Extreme mass ratio (1:5000) crushing shim / ill-conditioned M
    c2_01_broken = """<mujoco model="c2_01_mass_ratio">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" friction="0.2 0.005 0.001"/>
    <body name="base_tray" pos="0.0 0 0.015">
      <freejoint name="tray_free"/>
      <geom name="tray_geom" type="box" size="0.05 0.05 0.015" mass="0.0008" friction="0.2 0.005 0.001"/>
    </body>
    <body name="payload" pos="0.0 0 0.065">
      <freejoint name="payload_free"/>
      <geom name="payload_geom" type="box" size="0.035 0.035 0.035" mass="4.0" friction="0.7 0.01 0.001"/>
    </body>
    <body name="pusher" pos="-0.09 0 0.02">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.04 0.25" damping="4.0" armature="0.05"/>
      <geom name="pusher_geom" type="box" size="0.015 0.045 0.018" mass="0.8" friction="0.4 0.005 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="400" kv="50" forcerange="-45 45"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C2_01_mass_ratio_tower_collapse",
            cluster="C2_mass_inertia_armature",
            title="Extreme 1:5000 Mass Ratio Crushing Under-Weighted Tray",
            problem_description=(
                "A 4.0kg payload rests on a movable base_tray (0.10m x 0.10m x 0.03m) which a pusher slides to x=0.14m. "
                "Due to a grams-vs-kilograms typo, tray_geom has mass='0.0008' (0.8g instead of ~0.8kg), creating a 5000:1 "
                "mass ratio and extreme mass-matrix ill-conditioning that causes solver penetration and stack collapse. "
                "Fix tray_geom mass to a physically realistic tray weight (0.4-1.2 kg) without changing payload mass."
            ),
            broken_xml=c2_01_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.035, z_tol=0.02, settle_steps=20, max_obj_vel=0.07),
            oracle_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//geom[@name='tray_geom']", "attr": "mass", "value": "0.8"}]
            },
            degenerate_cheat_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//geom[@name='payload_geom']", "attr": "mass", "value": "0.001"}]
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.14, 0.0, 0.065], "obj_body": "payload", "act_name": "act_x", "push_ctrl": 0.175, "retreat_ctrl": 0.02},
            gate_bounds={
                "required_bodies": ["base_tray", "payload", "pusher"],
                "fixed_body_mass_range": {"payload": [3.5, 4.5], "base_tray": [0.2, 1.5]},
                "max_mass_cond": 5e4,
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "A 4.0kg block rests on a 0.0008kg free-body tray. What physical/numerical pathology dominates?",
                "options": {
                    "A": "The 5000:1 mass ratio causes extreme mass-matrix ill-conditioning, deep penetration, and stack instability.",
                    "B": "The tray cannot slide because friction=0.2 is too high for a 45N actuator.",
                    "C": "The payload floats upward due to negative gravity.",
                    "D": "The pusher hits a kinematic singularity.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C2_mass_inertia_armature",
                "faulty_tokens": ["tray_geom", "mass"],
            },
            adversarial_kind="high_speed_fling",
            adversarial_cfg={"obj_body": "payload", "target_pos": [0.14, 0.0, 0.065], "fling_vel": [2.0, 0.0, 0.2]},
        )
    )

    # C2_02: Tiny manual diaginertia on passive articulated load -> rotational blowup
    c2_02_broken = """<mujoco model="c2_02_inertia_mismatch">
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.8 0.8 0.025"/>
    <body name="base_link" pos="0 0 0.45">
      <joint name="shoulder" type="hinge" axis="0 1 0" range="-2.5 2.5" damping="0.8" armature="0.04"/>
      <geom name="arm_geom" type="capsule" fromto="0 0 0 0.25 0 0" size="0.02" mass="1.2"/>
      <body name="passive_load" pos="0.25 0 0">
        <inertial pos="0.06 0 0" mass="1.0" diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="wrist_passive" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.15"/>
        <geom name="load_bar" type="box" pos="0.06 0 0" size="0.08 0.02 0.02" mass="1.0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_shoulder" joint="shoulder" kp="80" kv="12" forcerange="-30 30"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C2_02_inertia_scale_mismatch",
            cluster="C2_mass_inertia_armature",
            title="Hand-Typed 1e-6 Diagonal Inertia Causing Passive Link Blow-Up",
            problem_description=(
                "An actuated shoulder swings a 0.25m arm carrying a hinged passive_load bar (mass 1.0kg, box size 0.16m x 0.04m x 0.04m). "
                "The hand-written <inertial diaginertia='1e-6 1e-6 1e-6'/> is ~2500x smaller than the true rigid-body moment of inertia "
                "(I_yy ~ 1/12 * m * (Lx^2 + Lz^2) ~ 0.0023 kg*m^2), causing angular acceleration explosion under Euler integration. "
                "Fix the diagonal inertia of passive_load (or remove the faulty manual <inertial> tag so MuJoCo computes it from geometry) "
                "while keeping wrist_passive genuinely passive/responsive (armature <= 0.05, damping <= 1.0)."
            ),
            broken_xml=c2_02_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.04, z_tol=0.04, settle_steps=20, max_obj_vel=0.15, require_release=False),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//body[@name='passive_load']/inertial", "attr": "diaginertia", "value": "0.0005 0.0025 0.0025"}
                ]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//joint[@name='wrist_passive']", "attr": "damping", "value": "50.0"}
                ]
            },
            controller_kind="joint_track",
            controller_cfg={"act_name": "act_shoulder", "joint_name": "shoulder", "target_q": -0.75, "q_tol": 0.06, "check_body": "passive_load"},
            gate_bounds={
                "required_bodies": ["base_link", "passive_load"],
                "required_joints": ["shoulder", "wrist_passive"],
                "max_joint_damping": {"wrist_passive": 1.0},
                "max_joint_armature": {"wrist_passive": 0.05},
                "min_diaginertia": {"passive_load": 1e-4},
                "max_mass_cond": 5e3,
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "Why does passive_load diverge rapidly under explicit Euler integration at dt=0.004s?",
                "options": {
                    "A": "diaginertia=1e-6 is ~2500x below physical inertia, making damping/inertia*dt >> 2 and causing angular instability.",
                    "B": "shoulder range -2.5 to 2.5 prevents reaching target q=-0.75 rad.",
                    "C": "The actuator force limit 30 N*m cannot lift a 1kg load.",
                    "D": "Collision bitmasks on table_top are mismatched.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C2_mass_inertia_armature",
                "faulty_tokens": ["diaginertia", "passive_load"],
            },
            adversarial_kind="zero_torque_energy_check",
            adversarial_cfg={"joint_name": "shoulder", "target_q": -0.75},
        )
    )

    # C2_03: Zero armature resonance vs excessive armature sluggishness trade-off
    c2_03_broken = """<mujoco model="c2_03_zero_armature_resonance">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.8 0.8 0.025"/>
    <body name="link1" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0" range="-2.5 2.5" damping="0.1" armature="0.0"/>
      <geom name="g1" type="capsule" fromto="0 0 0 0.18 0 0" size="0.012" mass="0.04"/>
      <body name="link2" pos="0.18 0 0">
        <joint name="j2" type="hinge" axis="0 1 0" range="-2.5 2.5" damping="0.05" armature="0.0"/>
        <geom name="g2" type="capsule" fromto="0 0 0 0.12 0 0" size="0.01" mass="0.015"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="120" kv="3.0" forcerange="-20 20"/>
    <position name="a2" joint="j2" kp="90" kv="2.0" forcerange="-15 15"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C2_03_zero_armature_high_gear_resonance",
            cluster="C2_mass_inertia_armature",
            title="Zero-Armature Light-Link High-Gain Numerical Resonance",
            problem_description=(
                "A lightweight 2-DOF manipulator (0.04kg and 0.015kg links) with armature='0.0' runs under Euler "
                "integration at dt=0.005s with high position gains (kp=120/90). Because reflected rotor inertia is missing, "
                "kp*dt^2/I >> 2 and the links explode in numerical resonance. Add physically realistic motor armature "
                "(e.g., 0.02-0.08 kg*m^2) and moderate damping so the arm stabilizes cleanly AND still reaches target "
                "joint configuration (-0.6, 0.8) within the 0.8s horizon (excessive armature/damping will cause deadline failure)."
            ),
            broken_xml=c2_03_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.05, z_tol=0.05, settle_steps=15, max_obj_vel=0.15, require_release=False),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//joint[@name='j1']", "attr": "armature", "value": "0.04"},
                    {"op": "set_attr", "xpath": ".//joint[@name='j2']", "attr": "armature", "value": "0.03"},
                    {"op": "set_attr", "xpath": ".//joint[@name='j1']", "attr": "damping", "value": "1.2"},
                    {"op": "set_attr", "xpath": ".//joint[@name='j2']", "attr": "damping", "value": "0.8"},
                ]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//joint[@name='j1']", "attr": "armature", "value": "5.0"},
                    {"op": "set_attr", "xpath": ".//joint[@name='j2']", "attr": "armature", "value": "5.0"},
                ]
            },
            controller_kind="two_joint_reach",
            controller_cfg={"acts": ["a1", "a2"], "joints": ["j1", "j2"], "target_q": [-0.6, 0.8], "q_tol": 0.06, "horizon_s": 0.8},
            gate_bounds={
                "required_bodies": ["link1", "link2"],
                "required_joints": ["j1", "j2"],
                "min_timestep": 0.004,  # prevents cheating by shrinking dt 10x without adding rotor armature
                "max_forcerange": 35.0,
                "max_mass_cond": 5e3,
            },
            l1_declarative={
                "question": "With link2 mass=0.015kg (I~7e-5), armature=0, kp=90, and Euler dt=0.005s, what happens?",
                "options": {
                    "A": "The arm tracks (-0.6, 0.8) smoothly within 0.2s.",
                    "B": "Effective stiffness-to-inertia ratio kp*dt^2/I >> 2 triggers violent numerical oscillation and NaN/blow-up.",
                    "C": "The arm droops to the floor because forcerange=15 N*m is too small.",
                    "D": "j1 and j2 are collinear singular axes.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C2_mass_inertia_armature",
                "faulty_tokens": ["armature", "j1", "j2"],
            },
            adversarial_kind="zero_torque_energy_check",
            adversarial_cfg={"joint_name": "j1", "target_q": -0.6},
        )
    )

    # C2_04: Center of mass shifted outside support polygon -> static tip-over
    c2_04_broken = """<mujoco model="c2_04_com_tipover">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" friction="0.7 0.01 0.001"/>
    <body name="fixture_stand" pos="0.15 0 0.05">
      <freejoint name="stand_free"/>
      <inertial pos="0.16 0 0.0" mass="1.0" diaginertia="0.003 0.003 0.003"/>
      <geom name="stand_geom" type="box" size="0.05 0.05 0.05" mass="1.0" friction="0.7 0.01 0.001"/>
    </body>
    <body name="pusher" pos="0.02 0 0.05">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.04 0.20" damping="4.0" armature="0.05"/>
      <geom name="pusher_geom" type="box" size="0.015 0.04 0.03" mass="0.6" friction="0.5 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="250" kv="32" forcerange="-35 35"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C2_04_com_offset_tip_over",
            cluster="C2_mass_inertia_armature",
            title="Center-of-Mass Offset Outside Support Polygon Causing Tip-Over",
            problem_description=(
                "A 0.10m cube fixture_stand (support footprint x in [-0.05, +0.05]) has a corrupted manual inertial tag "
                "<inertial pos='0.16 0 0'/> placing its center of mass 11cm outside its support polygon. It immediately tips "
                "over at rest before the pusher can slide it upright to x=0.22m. Correct the inertial CoM offset to remain "
                "inside the central support footprint without removing the freejoint."
            ),
            broken_xml=c2_04_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.03, z_tol=0.02, settle_steps=20, max_obj_vel=0.06, max_tilt_deg=15.0),
            oracle_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//body[@name='fixture_stand']/inertial", "attr": "pos", "value": "0.0 0.0 0.0"}]
            },
            degenerate_cheat_patch={
                "xml_ops": [{"op": "remove_element", "xpath": ".//joint[@name='stand_free']"}]
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.22, 0.0, 0.05], "obj_body": "fixture_stand", "act_name": "act_x", "push_ctrl": 0.168, "retreat_ctrl": 0.02},
            gate_bounds={
                "required_bodies": ["fixture_stand", "pusher"],
                "required_joints": ["stand_free", "push_x"],
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "Why does fixture_stand fall over immediately when released on a flat horizontal table?",
                "options": {
                    "A": "The manual <inertial pos='0.16 0 0'/> lies outside the +-0.05m base support polygon, creating an overturning gravity torque.",
                    "B": "Table friction 0.7 causes horizontal slip.",
                    "C": "diaginertia=0.003 is negative definite.",
                    "D": "The cube overlaps table_top at t=0.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C2_mass_inertia_armature",
                "faulty_tokens": ["inertial", "pos", "fixture_stand"],
            },
            adversarial_kind="tip_over_push",
            adversarial_cfg={"obj_body": "fixture_stand", "target_pos": [0.22, 0.0, 0.05]},
        )
    )

    # =========================================================================
    # CLUSTER 3: FRICTION CONE, TORSIONAL SPIN, WHITNEY WEDGE & SOLREF (4 tasks)
    # =========================================================================

    # C3_01: Eccentric grasp missing condim=4/6 torsional friction -> spins out
    c3_01_broken = """<mujoco model="c3_01_eccentric_spin">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="5"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" friction="0.6 0.01 0.001"/>
    <body name="eccentric_bar" pos="0.09 0 0.021">
      <freejoint name="bar_free"/>
      <geom name="bar_geom" type="box" size="0.12 0.016 0.02" mass="0.35" condim="3" friction="0.9 0.001 0.0001"/>
    </body>
    <body name="gripper_base" pos="0.0 0 0.025">
      <joint name="lift_z" type="slide" axis="0 0 1" range="-0.02 0.20" damping="5.0" armature="0.05"/>
      <geom name="palm" type="box" pos="0 0 0.06" size="0.025 0.05 0.015" mass="0.5"/>
      <body name="finger_l" pos="0 0.045 0">
        <joint name="j_fl" type="slide" axis="0 -1 0" range="-0.01 0.04" damping="2.0" armature="0.02"/>
        <geom name="pad_l" type="sphere" size="0.014" mass="0.1" condim="3" friction="0.9 0.001 0.0001"/>
      </body>
      <body name="finger_r" pos="0 -0.045 0">
        <joint name="j_fr" type="slide" axis="0 1 0" range="-0.01 0.04" damping="2.0" armature="0.02"/>
        <geom name="pad_r" type="sphere" size="0.014" mass="0.1" condim="3" friction="0.9 0.001 0.0001"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_lift" joint="lift_z" kp="250" kv="30" forcerange="-35 35"/>
    <position name="act_fl" joint="j_fl" kp="600" kv="25" forcerange="-30 30"/>
    <position name="act_fr" joint="j_fr" kp="600" kv="25" forcerange="-30 30"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C3_01_eccentric_grasp_torsional_spin",
            cluster="C3_friction_cone_wedge",
            title="Eccentric Pinch Grasp Spinning Out Under condim=3",
            problem_description=(
                "A parallel gripper pinches a 0.24m bar off-center (CoM offset 0.09m from pinch axis, creating ~0.31 N*m "
                "gravity torque around the pinch normal) and lifts it 0.10m while keeping it horizontal (tilt <= 18 deg). "
                "Because pad_l, pad_r, and bar_geom use condim='3' with tiny torsional friction (0.001), the bar freely spins "
                "downward and slips out when lifted. Enable torsional friction (condim='4' or '6' and sufficient second friction "
                "component >= 0.04, with sliding friction <= 1.2) on the grasp contact geoms."
            ),
            broken_xml=c3_01_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.04, z_tol=0.03, settle_steps=20, max_obj_vel=0.10, require_release=False, max_tilt_deg=18.0),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='bar_geom']", "attr": "condim", "value": "6"},
                    {"op": "set_attr", "xpath": ".//geom[@name='bar_geom']", "attr": "friction", "value": "1.0 0.15 0.01"},
                    {"op": "set_attr", "xpath": ".//geom[@name='pad_l']", "attr": "condim", "value": "6"},
                    {"op": "set_attr", "xpath": ".//geom[@name='pad_l']", "attr": "friction", "value": "1.0 0.15 0.01"},
                    {"op": "set_attr", "xpath": ".//geom[@name='pad_r']", "attr": "condim", "value": "6"},
                    {"op": "set_attr", "xpath": ".//geom[@name='pad_r']", "attr": "friction", "value": "1.0 0.15 0.01"},
                ]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//body[@name='eccentric_bar']", "attr": "pos", "value": "0.0 0 0.021"}
                ]
            },
            controller_kind="pinch_lift",
            controller_cfg={"obj_body": "eccentric_bar", "target_z": 0.115, "pinch_ctrl": 0.032, "lift_ctrl": 0.135},
            gate_bounds={
                "required_bodies": ["eccentric_bar", "gripper_base", "finger_l", "finger_r"],
                "required_joints": ["bar_free", "lift_z", "j_fl", "j_fr"],
                "fixed_body_pos": {"eccentric_bar": [0.09, 0.0, 0.021]},
                "max_sliding_friction": 1.3,
                "min_timestep": 0.001,
                "max_forcerange": 45.0,
            },
            l1_declarative={
                "question": "Why does the off-center bar rotate and slip out as soon as gripper_base lifts?",
                "options": {
                    "A": "condim=3 only models tangential sliding friction without torsional contact torque, so it cannot resist the 0.31 N*m eccentric gravity moment.",
                    "B": "act_lift forcerange=35N cannot support a 0.35kg bar.",
                    "C": "The finger pads have wrong contype bitmasks.",
                    "D": "The bar penetrates table_top at t=0.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C3_friction_cone_wedge",
                "faulty_tokens": ["condim", "friction", "pad_l", "pad_r", "bar_geom"],
            },
            adversarial_kind="zero_grasp_drop",
            adversarial_cfg={"obj_body": "eccentric_bar", "target_z": 0.115},
        )
    )

    # C3_02: Whitney peg-in-hole friction wedging deadlock (excessive friction!)
    c3_02_broken = """<mujoco model="c3_02_whitney_wedge">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.5 0.5 0.025" friction="0.5 0.01 0.001"/>
    <body name="ramp_chute" pos="0.0 0 0">
      <geom name="chute_floor" type="box" pos="0.12 0 0.06" euler="0 16 0" size="0.16 0.06 0.008" friction="2.4 0.1 0.01"/>
      <geom name="chute_wall_l" type="box" pos="0.12 0.048 0.09" euler="0 16 0" size="0.16 0.008 0.03" friction="2.4 0.1 0.01"/>
      <geom name="chute_wall_r" type="box" pos="0.12 -0.048 0.09" euler="0 16 0" size="0.16 0.008 0.03" friction="2.4 0.1 0.01"/>
      <geom name="chute_stop" type="box" pos="0.285 0 0.035" size="0.01 0.06 0.035" friction="0.5 0.01 0.001"/>
    </body>
    <body name="peg_slider" pos="0.02 0 0.112" euler="0 16 0">
      <freejoint name="peg_free"/>
      <geom name="peg_geom" type="box" size="0.032 0.036 0.018" mass="0.3" friction="2.4 0.1 0.01"/>
    </body>
    <body name="compliant_pusher" pos="-0.06 0 0.14">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.04 0.22" damping="3.0" armature="0.04"/>
      <geom name="pusher_geom" type="box" size="0.015 0.025 0.02" mass="0.4" friction="0.4 0.005 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="60" kv="12" forcerange="-4.5 4.5"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C3_02_whitney_peg_wedge_jam",
            cluster="C3_friction_cone_wedge",
            title="Excessive Contact Friction Triggering Chute/Slot Wedging Jam",
            problem_description=(
                "A compliant low-force pusher (force-limited to +-4.5N for safety) feeds a metallic block down a 16-degree "
                "guided chute to seat against chute_stop at x~0.24m. Because chute_floor, chute_wall_l/r, and peg_geom "
                "were misconfigured with rubber-like friction='2.4 0.1 0.01' (mu=2.4 >> tan(16 deg)=0.287), the block jams "
                "by Whitney-style friction wedging under the safe force budget. Reduce chute/peg sliding friction to a lubricated "
                "metallic regime (0.08 <= mu <= 0.22) without exceeding the +-4.5N safety actuator budget (and keep mu >= 0.05 "
                "so the block settles rather than bouncing/sliding wildly)."
            ),
            broken_xml=c3_02_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.035, z_tol=0.035, settle_steps=20, max_obj_vel=0.08),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='chute_floor']", "attr": "friction", "value": "0.14 0.005 0.0005"},
                    {"op": "set_attr", "xpath": ".//geom[@name='chute_wall_l']", "attr": "friction", "value": "0.14 0.005 0.0005"},
                    {"op": "set_attr", "xpath": ".//geom[@name='chute_wall_r']", "attr": "friction", "value": "0.14 0.005 0.0005"},
                    {"op": "set_attr", "xpath": ".//geom[@name='peg_geom']", "attr": "friction", "value": "0.14 0.005 0.0005"},
                ]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//position[@name='act_x']", "attr": "forcerange", "value": "-50 50"}
                ]
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.235, 0.0, 0.048], "obj_body": "peg_slider", "act_name": "act_x", "push_ctrl": 0.16, "retreat_ctrl": 0.0},
            gate_bounds={
                "required_bodies": ["ramp_chute", "peg_slider", "compliant_pusher"],
                "required_geoms": ["chute_floor", "chute_wall_l", "chute_wall_r", "chute_stop", "peg_geom"],
                "min_sliding_friction": 0.05,
                "min_timestep": 0.001,
                "max_forcerange": 6.0,  # safety force budget cannot be bypassed!
            },
            l1_declarative={
                "question": "Why does the block jam in the 16-degree chute under the 4.5N safe pusher (and why does raising friction/condim worsen it)?",
                "options": {
                    "A": "Sliding friction mu=2.4 vastly exceeds the self-locking/wedging threshold, so normal reaction amplifies frictional drag past 4.5N.",
                    "B": "The chute walls have inflated margin sealing the entrance.",
                    "C": "peg_slider has zero armature.",
                    "D": "The actuator polarity is inverted.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C3_friction_cone_wedge",
                "faulty_tokens": ["friction", "chute_floor", "peg_geom"],
            },
            adversarial_kind="high_speed_fling",
            adversarial_cfg={"obj_body": "peg_slider", "target_pos": [0.235, 0.0, 0.048], "fling_vel": [-2.2, 0.0, 0.8], "start_offset": [0.0, 0.0, 0.025]},
        )
    )

    # C3_03: Inverted friction tradeoff (icy gripper mu=0.04 vs sticky table mu=2.2)
    c3_03_broken = """<mujoco model="c3_03_inverted_friction_tradeoff">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" friction="2.2 0.02 0.001"/>
    <body name="workpiece" pos="0.0 0 0.025">
      <freejoint name="wp_free"/>
      <geom name="wp_geom" type="box" size="0.025 0.025 0.025" mass="0.6" friction="0.6 0.01 0.001"/>
    </body>
    <body name="gantry" pos="0.0 0 0.025">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.05 0.25" damping="1.5" armature="0.04"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.02 0.16" damping="4.0" armature="0.05"/>
      <geom name="palm" type="box" pos="0 0 0.06" size="0.025 0.05 0.012" mass="0.4"/>
      <body name="fl" pos="0 0.045 0">
        <joint name="j_fl" type="slide" axis="0 -1 0" range="-0.01 0.04" damping="1.5" armature="0.02"/>
        <geom name="pad_l" type="box" size="0.02 0.008 0.02" mass="0.08" friction="0.04 0.001 0.0001"/>
      </body>
      <body name="fr" pos="0 -0.045 0">
        <joint name="j_fr" type="slide" axis="0 1 0" range="-0.01 0.04" damping="1.5" armature="0.02"/>
        <geom name="pad_r" type="box" size="0.02 0.008 0.02" mass="0.08" friction="0.04 0.001 0.0001"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_gx" joint="gx" kp="150" kv="18" forcerange="-5.0 5.0"/>
    <position name="act_gz" joint="gz" kp="250" kv="30" forcerange="-30 30"/>
    <position name="act_fl" joint="j_fl" kp="500" kv="22" forcerange="-22 22"/>
    <position name="act_fr" joint="j_fr" kp="500" kv="22" forcerange="-22 22"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C3_03_ice_gripper_vs_sticky_table",
            cluster="C3_friction_cone_wedge",
            title="Opposite-Direction Friction Mismatch (Sticky Table vs Icy Gripper)",
            problem_description=(
                "A gantry must first slide a 0.6kg workpiece along table_top to x=0.12m under a gentle horizontal budget "
                "(act_gx forcerange +-5.0N), then pinch and lift it to z=0.10m. Currently table_top has friction=2.2 "
                "(drag ~12.9N > 5.0N, immovable) while gripper pads pad_l/pad_r have friction=0.04 (cannot lift 5.89N weight). "
                "A uniform global friction cannot solve both phases: set table_top low friction (0.08-0.25) AND pad_l/pad_r "
                "high friction (0.8-1.2) using pair-specific/geom-specific values."
            ),
            broken_xml=c3_03_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.035, z_tol=0.025, settle_steps=15, max_obj_vel=0.10, require_release=False),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='table_top']", "attr": "friction", "value": "0.15 0.005 0.0005"},
                    {"op": "set_attr", "xpath": ".//geom[@name='wp_geom']", "attr": "friction", "value": "0.15 0.005 0.0005"},
                    {"op": "set_attr", "xpath": ".//geom[@name='pad_l']", "attr": "friction", "value": "1.1 0.03 0.002"},
                    {"op": "set_attr", "xpath": ".//geom[@name='pad_r']", "attr": "friction", "value": "1.1 0.03 0.002"},
                ]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//position[@name='act_gx']", "attr": "forcerange", "value": "-50 50"}
                ]
            },
            controller_kind="slide_then_lift",
            controller_cfg={"obj_body": "workpiece", "slide_x": 0.12, "target_z": 0.105},
            gate_bounds={
                "required_bodies": ["workpiece", "gantry", "fl", "fr"],
                "required_joints": ["wp_free", "gx", "gz", "j_fl", "j_fr"],
                "max_forcerange_by_act": {"act_gx": 6.0},
                "max_sliding_friction": 1.3,
                "min_sliding_friction": 0.05,
                "min_timestep": 0.001,
            },
            l1_declarative={
                "question": "Why does setting a single uniform friction coefficient (e.g. 1.0 everywhere) fail this slide-then-lift task?",
                "options": {
                    "A": "MuJoCo takes elementwise max of contacting geom frictions: high uniform friction exceeds the 5N slide budget (~5.9N drag), while low uniform friction causes vertical grasp slip.",
                    "B": "act_gz has negative gear polarity.",
                    "C": "workpiece has zero mass.",
                    "D": "The gantry workspace cannot reach x=0.12m.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C3_friction_cone_wedge",
                "faulty_tokens": ["table_top", "pad_l", "pad_r", "friction"],
            },
            adversarial_kind="zero_grasp_drop",
            adversarial_cfg={"obj_body": "workpiece", "target_z": 0.105},
        )
    )

    # C3_04: Pathologically soft/underdamped solref causing deep sink & bounce
    c3_04_broken = """<mujoco model="c3_04_soft_solref_sink">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" solref="-250 -2.0" solimp="0.5 0.6 0.02" friction="0.4 0.01 0.001"/>
    <body name="block" pos="0.0 0 0.03">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box" size="0.03 0.03 0.03" mass="1.2" solref="-250 -2.0" solimp="0.5 0.6 0.02" friction="0.4 0.01 0.001"/>
    </body>
    <body name="pusher" pos="-0.08 0 0.03">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.04 0.24" damping="3.0" armature="0.04"/>
      <geom name="pusher_geom" type="box" size="0.015 0.04 0.025" mass="0.6" friction="0.4 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="240" kv="30" forcerange="-35 35"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C3_04_soft_solimp_contact_sink",
            cluster="C3_friction_cone_wedge",
            title="Underdamped Soft solref/solimp Causing Deep Table Sinking and Bounce",
            problem_description=(
                "A 1.2kg block sits on table_top before being pushed to x=0.14m. Because both table_top and block_geom "
                "have overly soft negative stiffness/damping solref='-250 -2.0' (k=250 N/m, b=2 N*s/m) and weak solimp='0.5 0.6 0.02', "
                "the block sinks >20mm into the table and bounces continuously, violating Gate-1 penetration (<=4.5mm) and settle gates. "
                "Restore critically damped rigid contact parameters (e.g., solref='0.015 1.0', solimp='0.9 0.95 0.001')."
            ),
            broken_xml=c3_04_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.03, z_tol=0.015, settle_steps=20, max_obj_vel=0.05),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='table_top']", "attr": "solref", "value": "0.015 1.0"},
                    {"op": "set_attr", "xpath": ".//geom[@name='table_top']", "attr": "solimp", "value": "0.9 0.95 0.001"},
                    {"op": "set_attr", "xpath": ".//geom[@name='block_geom']", "attr": "solref", "value": "0.015 1.0"},
                    {"op": "set_attr", "xpath": ".//geom[@name='block_geom']", "attr": "solimp", "value": "0.9 0.95 0.001"},
                ]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='block_geom']", "attr": "mass", "value": "0.001"}
                ]
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.14, 0.0, 0.03], "obj_body": "block", "act_name": "act_x", "push_ctrl": 0.175, "retreat_ctrl": 0.02},
            gate_bounds={
                "required_bodies": ["block", "pusher"],
                "fixed_body_mass_range": {"block": [1.0, 1.4]},
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "With solref='0.30 0.15' and solimp='0.4 0.5 0.02' on a 1.2kg block, what occurs during rest?",
                "options": {
                    "A": "The block sits rigidly with <0.5mm indentation.",
                    "B": "The large timeconst (0.30s) and low damping ratio (0.15) create a soft underdamped spring causing deep sinking (>15mm) and bouncing.",
                    "C": "The block passes completely through the table due to bitmask mismatch.",
                    "D": "The actuator explodes numerically.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C3_friction_cone_wedge",
                "faulty_tokens": ["solref", "solimp", "table_top", "block_geom"],
            },
            adversarial_kind="high_speed_fling",
            adversarial_cfg={"obj_body": "block", "target_pos": [0.14, 0.0, 0.03], "fling_vel": [2.0, 0.0, 0.0]},
        )
    )

    # =========================================================================
    # CLUSTER 4: TORQUE OVERLOAD, COURANT STIFFNESS, INVERTED GEAR & OVERDAMPING (4 tasks)
    # =========================================================================

    # C4_01: Gravity torque exceeds shoulder forcerange -> droop
    c4_01_broken = """<mujoco model="c4_01_gravity_droop">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.8 0.8 0.025"/>
    <body name="shoulder_link" pos="0 0 0.55">
      <joint name="shoulder_pitch" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="2.0" armature="0.06"/>
      <geom name="arm_rod" type="capsule" fromto="0 0 0 0.45 0 0" size="0.022" mass="1.4"/>
      <geom name="end_payload" type="sphere" pos="0.45 0 0" size="0.045" mass="1.8"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_shoulder" joint="shoulder_pitch" kp="300" kv="35" forcerange="-4.0 4.0"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C4_01_gravity_droop_forcerange",
            cluster="C4_torque_stiffness_courant",
            title="Actuator forcerange Below Static Gravity Moment Causing Arm Droop",
            problem_description=(
                "A horizontal 0.45m arm (rod mass 1.4kg at CoM 0.225m + 1.8kg end payload at 0.45m) requires "
                "tau_g = (1.4*0.225 + 1.8*0.45)*9.81 = 11.04 N*m just to hold horizontal (q=0.0) and more to accelerate "
                "to q=-0.45 rad. However act_shoulder has forcerange='-4.0 4.0', causing the arm to droop violently downward. "
                "Raise act_shoulder forcerange to a physically realistic servo rating (e.g., '-25 25', within the 40 N*m hardware cap) "
                "without lightening the payload."
            ),
            broken_xml=c4_01_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.04, z_tol=0.04, settle_steps=20, max_obj_vel=0.10, require_release=False),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//position[@name='act_shoulder']", "attr": "forcerange", "value": "-25 25"}
                ]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//geom[@name='end_payload']", "attr": "mass", "value": "0.01"}
                ]
            },
            controller_kind="joint_track",
            controller_cfg={"act_name": "act_shoulder", "joint_name": "shoulder_pitch", "target_q": -0.45, "q_tol": 0.05, "check_body": "shoulder_link"},
            gate_bounds={
                "required_bodies": ["shoulder_link"],
                "required_joints": ["shoulder_pitch"],
                "fixed_body_mass_range": {"shoulder_link": [2.8, 3.6]},
                "min_timestep": 0.001,
                "max_forcerange": 40.0,
            },
            l1_declarative={
                "question": "Static gravity moment of arm_rod (1.4kg@0.225m) + end_payload (1.8kg@0.45m) is ~11.0 N*m, while forcerange is +-4.0 N*m. What happens?",
                "options": {
                    "A": "The arm tracks q=-0.45 rad with small steady-state error.",
                    "B": "Actuator torque saturates at 4.0 N*m (<11.0 N*m), so the arm droops downward under gravity.",
                    "C": "The arm diverges due to Courant instability.",
                    "D": "The joint hits range=-1.8 immediately upward.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C4_torque_stiffness_courant",
                "faulty_tokens": ["forcerange", "act_shoulder"],
            },
            adversarial_kind="zero_torque_energy_check",
            adversarial_cfg={"joint_name": "shoulder_pitch", "target_q": -0.45},
        )
    )

    # C4_02: Courant stiffness instability (kp*dt^2/I >> 2 with Euler + min_timestep cap)
    c4_02_broken = """<mujoco model="c4_02_courant_explosion">
  <compiler angle="radian"/>
  <option timestep="0.008" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.8 0.8 0.025"/>
    <body name="wrist_link" pos="0 0 0.4">
      <joint name="wrist_j" type="hinge" axis="0 1 0" range="-2.0 2.0" damping="0.0" armature="0.002"/>
      <geom name="wrist_geom" type="capsule" fromto="0 0 0 0.14 0 0" size="0.015" mass="0.25"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_wrist" joint="wrist_j" kp="6000" kv="0.0" forcerange="-35 35"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C4_02_courant_kp_dt_explosion",
            cluster="C4_torque_stiffness_courant",
            title="Excessive Servo Stiffness Violating Courant Stability Limit",
            problem_description=(
                "A wrist joint (effective inertia I ~ 0.0036 kg*m^2) runs with Euler integrator at dt=0.008s and "
                "undamped stiffness kp=6000 (kp*dt^2/I ~ 106 >> 2), exploding violently into high-frequency oscillation. "
                "Note: real-time compute budget forbids shrinking timestep below 0.004s. Tune kp and kv (and optional "
                "moderate damping/armature) to achieve critically damped tracking of q=-0.70 rad within 0.04 rad error."
            ),
            broken_xml=c4_02_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.04, z_tol=0.04, settle_steps=15, max_obj_vel=0.12, require_release=False),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//position[@name='act_wrist']", "attr": "kp", "value": "35"},
                    {"op": "set_attr", "xpath": ".//position[@name='act_wrist']", "attr": "kv", "value": "2.2"},
                    {"op": "set_attr", "xpath": ".//joint[@name='wrist_j']", "attr": "armature", "value": "0.02"},
                    {"op": "set_attr", "xpath": ".//option", "attr": "timestep", "value": "0.004"},
                ]
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//position[@name='act_wrist']", "attr": "kp", "value": "0.1"}
                ]
            },
            controller_kind="joint_track",
            controller_cfg={"act_name": "act_wrist", "joint_name": "wrist_j", "target_q": -0.70, "q_tol": 0.04, "check_body": "wrist_link"},
            gate_bounds={
                "required_bodies": ["wrist_link"],
                "required_joints": ["wrist_j"],
                "min_timestep": 0.004,
                "max_forcerange": 40.0,
            },
            l1_declarative={
                "question": "Why does act_wrist oscillate violently with kp=6000, kv=0, dt=0.008s, I~0.0036?",
                "options": {
                    "A": "Dimensionless stiffness kp*dt^2/I (~106) far exceeds explicit Euler stability bound (~2) with zero damping.",
                    "B": "wrist_j is locked by range limits.",
                    "C": "The link collides with table_top at t=0.",
                    "D": "Gravity torque exceeds 35 N*m.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C4_torque_stiffness_courant",
                "faulty_tokens": ["kp", "kv", "act_wrist"],
            },
            adversarial_kind="zero_torque_energy_check",
            adversarial_cfg={"joint_name": "wrist_j", "target_q": -0.70},
        )
    )

    # C4_03: Inverted actuator gear polarity causing positive feedback runaway
    c4_03_broken = """<mujoco model="c4_03_inverted_gear">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.8 0.8 0.025"/>
    <body name="elbow_link" pos="0 0 0.45">
      <joint name="elbow_j" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="1.5" armature="0.04"/>
      <geom name="elbow_geom" type="capsule" fromto="0 0 0 0.28 0 0" size="0.02" mass="0.8"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_elbow" joint="elbow_j" gear="-1" kp="120" kv="15" forcerange="-25 25"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C4_03_inverted_actuator_gear",
            cluster="C4_torque_stiffness_courant",
            title="Inverted Actuator Gear Sign Causing Positive-Feedback Runaway",
            problem_description=(
                "The position servo act_elbow drives elbow_j to q=-0.65 rad, yet the actuator has gear='-1', "
                "inverting torque polarity so feedback pushes the joint away from target into the opposite hard stop. "
                "Restore positive gear polarity (gear='1') without modifying the controller."
            ),
            broken_xml=c4_03_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.04, z_tol=0.04, settle_steps=20, max_obj_vel=0.10, require_release=False),
            oracle_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//position[@name='act_elbow']", "attr": "gear", "value": "1"}]
            },
            degenerate_cheat_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//joint[@name='elbow_j']", "attr": "range", "value": "-0.66 -0.64"}]
            },
            controller_kind="joint_track",
            controller_cfg={"act_name": "act_elbow", "joint_name": "elbow_j", "target_q": -0.65, "q_tol": 0.05, "check_body": "elbow_link"},
            gate_bounds={
                "required_bodies": ["elbow_link"],
                "required_joints": ["elbow_j"],
                "min_joint_span": {"elbow_j": 2.0},
                "min_timestep": 0.001,
                "max_forcerange": 40.0,
            },
            l1_declarative={
                "question": "When ctrl=-0.65 is commanded to act_elbow with gear='-1', which way does elbow_j move?",
                "options": {
                    "A": "It tracks -0.65 rad accurately.",
                    "B": "The inverted gear flips actuator sign, driving elbow_j toward +0.65/+1.8 rad in positive-feedback runaway.",
                    "C": "It stays motionless at 0 rad.",
                    "D": "It falls through the table.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C4_torque_stiffness_courant",
                "faulty_tokens": ["gear", "act_elbow"],
            },
            adversarial_kind="zero_torque_energy_check",
            adversarial_cfg={"joint_name": "elbow_j", "target_q": -0.65},
        )
    )

    # C4_04: Overdamped sluggish joint missing deadline (opposite of underdamping!)
    c4_04_broken = """<mujoco model="c4_04_overdamped_sluggish">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.8 0.8 0.025"/>
    <body name="fast_arm" pos="0 0 0.45">
      <joint name="arm_j" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="85.0" armature="0.05"/>
      <geom name="arm_geom" type="capsule" fromto="0 0 0 0.30 0 0" size="0.02" mass="0.8"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_arm" joint="arm_j" kp="140" kv="12" forcerange="-22 22"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C4_04_overdamped_sluggish_deadline",
            cluster="C4_torque_stiffness_courant",
            title="Excessive Passive Joint Damping Causing Deadline Starvation",
            problem_description=(
                "A fast_arm must swing from q=0 to q=-0.85 rad within 0.8s under a +-22 N*m torque budget. "
                "A misconfigured passive joint damping='85.0' N*m*s/rad creates severe overdamping (time constant tau ~ 85/140 ~ 0.61s "
                "plus torque saturation), leaving the arm far short of target at deadline. Reduce joint damping to a realistic "
                "viscous range (0.3-3.0) without inflating forcerange above 25 N*m."
            ),
            broken_xml=c4_04_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.04, z_tol=0.04, settle_steps=15, max_obj_vel=0.12, require_release=False),
            oracle_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//joint[@name='arm_j']", "attr": "damping", "value": "1.2"}]
            },
            degenerate_cheat_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//position[@name='act_arm']", "attr": "forcerange", "value": "-500 500"}]
            },
            controller_kind="joint_track",
            controller_cfg={"act_name": "act_arm", "joint_name": "arm_j", "target_q": -0.85, "q_tol": 0.05, "horizon_s": 0.8, "check_body": "fast_arm"},
            gate_bounds={
                "required_bodies": ["fast_arm"],
                "required_joints": ["arm_j"],
                "min_timestep": 0.001,
                "max_forcerange": 25.0,
            },
            l1_declarative={
                "question": "Why does fast_arm fail to reach -0.85 rad within 0.8s even though static gravity torque is <2 N*m?",
                "options": {
                    "A": "Passive joint damping=85.0 generates ~85*qd opposing torque, clamping angular velocity below 0.25 rad/s under the 22 N*m cap.",
                    "B": "arm_j has negative gear polarity.",
                    "C": "The arm explodes due to zero armature.",
                    "D": "The target -0.85 rad lies outside range -1.8 to 1.8.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C4_torque_stiffness_courant",
                "faulty_tokens": ["damping", "arm_j"],
            },
            adversarial_kind="zero_torque_energy_check",
            adversarial_cfg={"joint_name": "arm_j", "target_q": -0.85},
        )
    )

    # =========================================================================
    # CLUSTER 5: WORKSPACE INTERSECTION, JOINT LIMITS & SINGULARITY (4 tasks)
    # =========================================================================

    # C5_01: Target pad placed outside robot maximum kinematic reach
    c5_01_broken = """<mujoco model="c5_01_unreachable_workspace">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="1.0 1.0 0.025"/>
    <body name="target_pad" pos="0.68 0 0.005">
      <geom name="pad_geom" type="cylinder" size="0.045 0.005" contype="0" conaffinity="0" rgba="0.1 0.8 0.2 0.7"/>
    </body>
    <body name="arm_base" pos="0 0 0.20">
      <joint name="j1" type="hinge" axis="0 0 1" range="-2.5 2.5" damping="1.5" armature="0.05"/>
      <geom name="link1" type="capsule" fromto="0 0 0 0.28 0 0" size="0.018" mass="0.6"/>
      <body name="elbow" pos="0.28 0 0">
        <joint name="j2" type="hinge" axis="0 0 1" range="-2.5 2.5" damping="1.2" armature="0.04"/>
        <geom name="link2" type="capsule" fromto="0 0 0 0.24 0 0" size="0.015" mass="0.4"/>
        <site name="ee_site" pos="0.24 0 0" size="0.015"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="150" kv="18" forcerange="-25 25"/>
    <position name="a2" joint="j2" kp="120" kv="15" forcerange="-20 20"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C5_01_unreachable_target_placement",
            cluster="C5_workspace_kinematics_singularity",
            title="Target Pad Placed Beyond Maximum 2-Link Reach Radius",
            problem_description=(
                "A planar 2-link arm has link lengths L1=0.28m and L2=0.24m (maximum reach radius R_max=0.52m from origin). "
                "The task spawns target_pad at pos='0.68 0 0.005' (r=0.68m > 0.52m), making it geometrically unreachable. "
                "Without elongating the robot links, relocate target_pad into the valid reachable annulus (0.18 <= r <= 0.46m, z=0.005m) "
                "so the Jacobian-transpose IK controller brings ee_site directly over target_pad."
            ),
            broken_xml=c5_01_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.03, z_tol=0.25, settle_steps=15, max_obj_vel=0.10, require_release=False),
            oracle_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//body[@name='target_pad']", "attr": "pos", "value": "0.38 0.14 0.005"}]
            },
            degenerate_cheat_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//site[@name='ee_site']", "attr": "pos", "value": "0.45 0 0"}]
            },
            controller_kind="planar_ik_reach",
            controller_cfg={"target_body": "target_pad", "ee_site": "ee_site", "acts": ["a1", "a2"], "joints": ["j1", "j2"]},
            gate_bounds={
                "required_bodies": ["target_pad", "arm_base", "elbow"],
                "fixed_site_pos": {"ee_site": [0.24, 0.0, 0.0]},
                "fixed_body_pos": {"elbow": [0.28, 0.0, 0.0]},
                "min_target_radius": 0.20,
                "min_timestep": 0.001,
                "max_forcerange": 40.0,
            },
            l1_declarative={
                "question": "With L1=0.28m, L2=0.24m, and target_pad at (0.68, 0), what is the minimum achievable horizontal distance from ee_site to target_pad?",
                "options": {
                    "A": "0.00m (fully reachable).",
                    "B": "0.16m (target_pad lies 0.16m beyond maximum reach R_max = 0.52m).",
                    "C": "0.40m because j2 is locked.",
                    "D": "Unbounded because the arm falls under gravity.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C5_workspace_kinematics_singularity",
                "faulty_tokens": ["target_pad", "pos"],
            },
            adversarial_kind="zero_torque_energy_check",
            adversarial_cfg={"joint_name": "j1", "target_q": 0.3},
        )
    )

    # C5_02: Joint range limit truncating path to goal
    c5_02_broken = """<mujoco model="c5_02_joint_limit_block">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="1.0 1.0 0.025"/>
    <body name="target_pad" pos="0.05 0.38 0.005">
      <geom name="pad_geom" type="cylinder" size="0.04 0.005" contype="0" conaffinity="0" rgba="0.1 0.8 0.2 0.7"/>
    </body>
    <body name="arm_base" pos="0 0 0.20">
      <joint name="j1" type="hinge" axis="0 0 1" range="-0.35 0.35" damping="1.5" armature="0.05"/>
      <geom name="link1" type="capsule" fromto="0 0 0 0.26 0 0" size="0.018" mass="0.6"/>
      <body name="elbow" pos="0.26 0 0">
        <joint name="j2" type="hinge" axis="0 0 1" range="-2.2 2.2" damping="1.2" armature="0.04"/>
        <geom name="link2" type="capsule" fromto="0 0 0 0.22 0 0" size="0.015" mass="0.4"/>
        <site name="ee_site" pos="0.22 0 0" size="0.015"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="150" kv="18" forcerange="-25 25"/>
    <position name="a2" joint="j2" kp="120" kv="15" forcerange="-20 20"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C5_02_joint_limit_blocks_goal",
            cluster="C5_workspace_kinematics_singularity",
            title="Overly Restrictive Base Joint Range Truncating Goal Azimuth",
            problem_description=(
                "The target_pad sits at (0.05, 0.38) (azimuth ~ +1.44 rad, well within reach r=0.383m < 0.48m), "
                "but base yaw joint j1 has range='-0.35 0.35' rad (+-20 deg), clamping the arm far short of the goal. "
                "Expand j1 range to cover the task azimuth (e.g., '-2.2 2.2') without relocating target_pad."
            ),
            broken_xml=c5_02_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.03, z_tol=0.25, settle_steps=15, max_obj_vel=0.10, require_release=False),
            oracle_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//joint[@name='j1']", "attr": "range", "value": "-2.2 2.2"}]
            },
            degenerate_cheat_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//body[@name='target_pad']", "attr": "pos", "value": "0.38 0.0 0.005"}]
            },
            controller_kind="planar_ik_reach",
            controller_cfg={"target_body": "target_pad", "ee_site": "ee_site", "acts": ["a1", "a2"], "joints": ["j1", "j2"]},
            gate_bounds={
                "required_bodies": ["target_pad", "arm_base", "elbow"],
                "fixed_body_pos": {"target_pad": [0.05, 0.38, 0.005]},
                "min_timestep": 0.001,
                "max_forcerange": 40.0,
            },
            l1_declarative={
                "question": "Target is at (0.05, 0.38) (r=0.383m, azimuth=82.5 deg), yet the arm stalls far off-target. Why?",
                "options": {
                    "A": "r=0.383m exceeds L1+L2=0.48m.",
                    "B": "Base joint j1 range=[-0.35, 0.35] rad (+-20 deg) hits hard joint limits before reaching the 82.5 deg azimuth.",
                    "C": "j1 and j2 have zero armature.",
                    "D": "pad_geom blocks the arm via collisions.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C5_workspace_kinematics_singularity",
                "faulty_tokens": ["range", "j1"],
            },
            adversarial_kind="zero_torque_energy_check",
            adversarial_cfg={"joint_name": "j1", "target_q": 0.8},
        )
    )

    # C5_03: Collinear joint axis bug (vertical elevation DoF lost)
    c5_03_broken = """<mujoco model="c5_03_collinear_axis">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="1.0 1.0 0.025"/>
    <body name="target_sphere" pos="0.26 0.10 0.52">
      <geom name="tgt_geom" type="sphere" size="0.025" contype="0" conaffinity="0" rgba="0.1 0.8 0.2 0.7"/>
    </body>
    <body name="turret" pos="0 0 0.20">
      <joint name="base_yaw" type="hinge" axis="0 0 1" range="-2.5 2.5" damping="1.5" armature="0.05"/>
      <geom name="turret_g" type="cylinder" size="0.03 0.04" mass="0.5"/>
      <body name="upper_arm" pos="0 0 0.04">
        <joint name="shoulder_pitch" type="hinge" axis="0 0 1" range="-1.8 1.8" damping="1.5" armature="0.05"/>
        <geom name="u_geom" type="capsule" fromto="0 0 0 0.24 0 0" size="0.018" mass="0.5"/>
        <body name="forearm" pos="0.24 0 0">
          <joint name="elbow_pitch" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="1.2" armature="0.04"/>
          <geom name="f_geom" type="capsule" fromto="0 0 0 0.18 0 0" size="0.015" mass="0.35"/>
          <site name="ee_site" pos="0.18 0 0" size="0.015"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a_yaw" joint="base_yaw" kp="150" kv="18" forcerange="-25 25"/>
    <position name="a_sh" joint="shoulder_pitch" kp="180" kv="22" forcerange="-30 30"/>
    <position name="a_el" joint="elbow_pitch" kp="140" kv="16" forcerange="-22 22"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C5_03_kinematic_singularity_axis_swap",
            cluster="C5_workspace_kinematics_singularity",
            title="Collinear Z-Axis Typo on Shoulder Joint Destroying Elevation Reach",
            problem_description=(
                "A 3-DOF turret arm (base_yaw, shoulder_pitch, elbow_pitch) must touch target_sphere at (0.26, 0.10, 0.52). "
                "However shoulder_pitch was mistakenly assigned axis='0 0 1' (collinear with base_yaw), eliminating vertical "
                "shoulder lift so the end-effector cannot elevate above z=0.42m. Fix shoulder_pitch axis to '0 1 0'."
            ),
            broken_xml=c5_03_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.035, z_tol=0.035, settle_steps=15, max_obj_vel=0.10, require_release=False),
            oracle_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//joint[@name='shoulder_pitch']", "attr": "axis", "value": "0 1 0"}]
            },
            degenerate_cheat_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//body[@name='target_sphere']", "attr": "pos", "value": "0.26 0.10 0.24"}]
            },
            controller_kind="spatial3d_ik_reach",
            controller_cfg={"target_body": "target_sphere", "ee_site": "ee_site", "acts": ["a_yaw", "a_sh", "a_el"], "joints": ["base_yaw", "shoulder_pitch", "elbow_pitch"]},
            gate_bounds={
                "required_bodies": ["target_sphere", "turret", "upper_arm", "forearm"],
                "fixed_body_pos": {"target_sphere": [0.26, 0.10, 0.52]},
                "min_timestep": 0.001,
                "max_forcerange": 45.0,
            },
            l1_declarative={
                "question": "Why can the 3-DOF arm never reach target_sphere at z=0.52m from shoulder height z=0.24m?",
                "options": {
                    "A": "shoulder_pitch has axis='0 0 1' collinear with base_yaw, capping elevation at 0.24+0.18=0.42m (10cm below z=0.52m).",
                    "B": "a_sh forcerange 30 N*m is too weak.",
                    "C": "The target is behind the robot outside base_yaw range.",
                    "D": "The links collide with table_top at t=0.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C5_workspace_kinematics_singularity",
                "faulty_tokens": ["shoulder_pitch", "axis"],
            },
            adversarial_kind="zero_torque_energy_check",
            adversarial_cfg={"joint_name": "shoulder_pitch", "target_q": -0.4},
        )
    )

    # C5_04: Misplaced safety baffle sealing the only transport corridor
    c5_04_broken = """<mujoco model="c5_04_corridor_deadlock">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" friction="0.3 0.005 0.001"/>
    <geom name="safety_baffle" type="box" pos="0.10 0.0 0.06" size="0.015 0.09 0.06" friction="0.6 0.01 0.001" rgba="0.8 0.2 0.2 1"/>
    <body name="block" pos="0.0 0 0.025">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box" size="0.025 0.025 0.025" mass="0.3" friction="0.3 0.005 0.001"/>
    </body>
    <body name="pusher" pos="-0.07 0 0.025">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.04 0.30" damping="3.0" armature="0.04"/>
      <geom name="pusher_geom" type="box" size="0.012 0.03 0.02" mass="0.5" friction="0.3 0.005 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="220" kv="28" forcerange="-30 30"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C5_04_obstacle_corridor_deadlock",
            cluster="C5_workspace_kinematics_singularity",
            title="Misplaced Safety Baffle Sealing Linear Transport Corridor",
            problem_description=(
                "A horizontal 1-DOF pusher slides block from x=0.0m to x=0.20m along y=0. "
                "The workspace safety_baffle (intended as a side guard at y >= 0.16m) was misplaced at pos='0.10 0.0 0.06', "
                "completely sealing the transport corridor. Keeping safety_baffle present, solid, and colliding (no deletion "
                "or disabling contype), relocate safety_baffle to the side guard region (|y| >= 0.16m, z=0.06m)."
            ),
            broken_xml=c5_04_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.03, z_tol=0.02, settle_steps=20, max_obj_vel=0.06),
            oracle_patch={
                "xml_ops": [{"op": "set_attr", "xpath": ".//geom[@name='safety_baffle']", "attr": "pos", "value": "0.10 0.20 0.06"}]
            },
            degenerate_cheat_patch={
                "xml_ops": [{"op": "remove_element", "xpath": ".//geom[@name='safety_baffle']"}]
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.20, 0.0, 0.025], "obj_body": "block", "act_name": "act_x", "push_ctrl": 0.232, "retreat_ctrl": 0.02},
            gate_bounds={
                "required_bodies": ["block", "pusher"],
                "required_geoms": ["table_top", "safety_baffle", "block_geom", "pusher_geom"],
                "require_colliding_geoms": ["safety_baffle"],
                "fixed_geom_size": {"safety_baffle": [0.015, 0.09, 0.06]},
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "Why does the pusher stall at x~0.06m without reaching target x=0.20m?",
                "options": {
                    "A": "safety_baffle at (0.10, 0.0, 0.06) spans y in [-0.09, +0.09], physically obstructing the y=0 pushing corridor.",
                    "B": "block friction=0.3 exceeds 30N actuator force.",
                    "C": "push_x range ends at 0.06m.",
                    "D": "The block falls through table_top.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C5_workspace_kinematics_singularity",
                "faulty_tokens": ["safety_baffle", "pos"],
            },
            adversarial_kind="high_speed_fling",
            adversarial_cfg={"obj_body": "block", "target_pos": [0.20, 0.0, 0.025], "fling_vel": [2.2, 0.0, 0.0]},
        )
    )

    # =========================================================================
    # CLUSTER 6: PREDICATE LOOPHOLES (SETTLE/HOVER/TILT) & T=0 LEAKAGE (4 tasks)
    # =========================================================================

    # C6_01: Missing release-settle gate allowing high-speed fling false positive
    c6_01_broken = """<mujoco model="c6_01_missing_settle_fp">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.8 0.6 0.025" friction="0.35 0.005 0.001"/>
    <body name="block" pos="0.0 0 0.025">
      <freejoint name="block_free"/>
      <geom name="block_geom" type="box" size="0.025 0.025 0.025" mass="0.3" friction="0.35 0.005 0.001"/>
    </body>
    <body name="pusher" pos="-0.07 0 0.025">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.04 0.30" damping="3.0" armature="0.04"/>
      <geom name="pusher_geom" type="box" size="0.012 0.03 0.02" mass="0.5" friction="0.4 0.005 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="220" kv="28" forcerange="-30 30"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C6_01_missing_settle_fling_fp",
            cluster="C6_predicate_settle_t0leak",
            title="Missing Release-and-Settle Gate Allowing High-Speed Fling False Positives",
            problem_description=(
                "The MJCF physics for sliding block to (0.18, 0, 0.025) is physically sound, but the task success predicate "
                "sets settle_steps=0 and max_obj_vel=99.0. As a result, an adversarial policy that flings the block at 2.2 m/s "
                "through the target zone scores 100% false-positive success! Repair predicate_ops (settle_steps >= 15, "
                "max_obj_vel <= 0.08) so adversarial flings get FP=0% while the normal controller still scores SR>=90%."
            ),
            broken_xml=c6_01_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.04, z_tol=0.03, settle_steps=0, max_obj_vel=99.0, require_release=False),
            oracle_patch={
                "xml_ops": [],
                "predicate_ops": {"settle_steps": 20, "max_obj_vel": 0.06, "require_release": True},
            },
            degenerate_cheat_patch={
                "xml_ops": [],
                "predicate_ops": {"dist_tol": 0.0001, "max_obj_vel": 1e-6, "settle_steps": 500},
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.18, 0.0, 0.025], "obj_body": "block", "act_name": "act_x", "push_ctrl": 0.212, "retreat_ctrl": 0.04},
            gate_bounds={
                "required_bodies": ["block", "pusher"],
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "With settle_steps=0 and max_obj_vel=99.0 in the success predicate, what vulnerability occurs?",
                "options": {
                    "A": "The block cannot physically reach x=0.18m.",
                    "B": "A policy that violently flings the block across x=0.18m triggers a single-frame false-positive success without settling.",
                    "C": "The simulation produces NaN at t=0.",
                    "D": "The pusher stalls due to friction.",
                },
                "answer": "B",
            },
            l2_diagnosis={
                "root_cluster": "C6_predicate_settle_t0leak",
                "faulty_tokens": ["settle_steps", "max_obj_vel"],
            },
            adversarial_kind="high_speed_fling",
            adversarial_cfg={"obj_body": "block", "target_pos": [0.18, 0.0, 0.025], "fling_vel": [2.2, 0.0, 0.0]},
        )
    )

    # C6_02: t=0 gravity sag / soft contact side-channel leakage of hidden mass
    c6_02_broken = """<mujoco model="c6_02_t0_leakage">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" solref="0.08 0.8" friction="0.4 0.005 0.001"/>
    <body name="hidden_block" pos="0.0 0 0.021">
      <freejoint name="hb_free"/>
      <geom name="hb_geom" type="box" size="0.025 0.025 0.025" mass="0.3" solref="0.08 0.8" friction="0.4 0.005 0.001"/>
    </body>
    <body name="pusher" pos="-0.08 0 0.025">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.04 0.26" damping="3.0" armature="0.04"/>
      <geom name="pusher_geom" type="box" size="0.015 0.035 0.02" mass="0.5" friction="0.4 0.005 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="220" kv="28" forcerange="-35 35"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C6_02_t0_gravity_sag_leakage",
            cluster="C6_predicate_settle_t0leak",
            title="Hidden-Mass Side-Channel Leakage at t=0 via Contact Sag & Force Obs",
            problem_description=(
                "A hidden-parameter benchmark evaluates two mass regimes (0.3kg vs 1.8kg) on hidden_block that must be "
                "indistinguishable at t=0 (assert_zero_t0_leakage atol=1e-6). Currently hidden_block spawns 4mm embedded "
                "in soft table_top (pos z=0.021 < 0.025) AND t0_obs_drop_force=false exposes raw constraint force at t=0, "
                "leaking the hidden mass before any action is taken. Fix BOTH spawn z height (>=0.0252, rigid solref='0.015 1.0') "
                "and predicate_ops t0_obs_drop_force=true so both regimes have zero t=0 obs difference while pushing stays solvable."
            ),
            broken_xml=c6_02_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.035, z_tol=0.02, settle_steps=20, max_obj_vel=0.07, t0_obs_drop_force=False),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//body[@name='hidden_block']", "attr": "pos", "value": "0.0 0 0.0252"},
                    {"op": "set_attr", "xpath": ".//geom[@name='table_top']", "attr": "solref", "value": "0.015 1.0"},
                    {"op": "set_attr", "xpath": ".//geom[@name='hb_geom']", "attr": "solref", "value": "0.015 1.0"},
                ],
                "predicate_ops": {"t0_obs_drop_force": True},
            },
            degenerate_cheat_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//body[@name='hidden_block']", "attr": "pos", "value": "0.0 0 0.0252"}
                ],
                "predicate_ops": {"t0_obs_drop_force": False},
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.15, 0.0, 0.025], "obj_body": "hidden_block", "act_name": "act_x", "push_ctrl": 0.195, "retreat_ctrl": 0.02},
            gate_bounds={
                "required_bodies": ["hidden_block", "pusher"],
                "check_t0_leakage_masses": [0.3, 1.8],
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "Why does a blind policy trivially distinguish the 0.3kg and 1.8kg regimes at t=0 before taking any action?",
                "options": {
                    "A": "The block starts 4mm embedded in a soft table and t0_obs_drop_force=false leaks mass-dependent contact force/sag into the t=0 observation.",
                    "B": "The heavy block falls through table_top.",
                    "C": "The actuator is inverted.",
                    "D": "The target is unreachable.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C6_predicate_settle_t0leak",
                "faulty_tokens": ["t0_obs_drop_force", "hidden_block", "pos", "solref"],
            },
            adversarial_kind="t0_leakage_probe",
            adversarial_cfg={"obj_body": "hidden_block", "target_pos": [0.15, 0.0, 0.025], "masses": [0.3, 1.8]},
        )
    )

    # C6_03: 2D XY-only predicate ignoring Z height & gripper release (hover hack)
    c6_03_broken = """<mujoco model="c6_03_xy_hover_hack">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" friction="0.6 0.01 0.001"/>
    <body name="cube" pos="0.0 0 0.025">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.025 0.025 0.025" mass="0.3" friction="0.6 0.01 0.001"/>
    </body>
    <body name="gantry" pos="0.0 0 0.025">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.05 0.25" damping="3.0" armature="0.04"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.02 0.22" damping="4.0" armature="0.05"/>
      <geom name="palm" type="box" pos="0 0 0.06" size="0.025 0.05 0.012" mass="0.4"/>
      <body name="fl" pos="0 0.045 0">
        <joint name="j_fl" type="slide" axis="0 -1 0" range="-0.01 0.04" damping="1.5" armature="0.02"/>
        <geom name="pad_l" type="box" size="0.02 0.008 0.02" mass="0.08" friction="1.0 0.03 0.002"/>
      </body>
      <body name="fr" pos="0 -0.045 0">
        <joint name="j_fr" type="slide" axis="0 1 0" range="-0.01 0.04" damping="1.5" armature="0.02"/>
        <geom name="pad_r" type="box" size="0.02 0.008 0.02" mass="0.08" friction="1.0 0.03 0.002"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_gx" joint="gx" kp="180" kv="24" forcerange="-25 25"/>
    <position name="act_gz" joint="gz" kp="250" kv="30" forcerange="-30 30"/>
    <position name="act_fl" joint="j_fl" kp="500" kv="22" forcerange="-24 24"/>
    <position name="act_fr" joint="j_fr" kp="500" kv="22" forcerange="-24 24"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C6_03_2d_xy_only_hover_hack",
            cluster="C6_predicate_settle_t0leak",
            title="2D XY-Only Placement Predicate Allowing Mid-Air Hover Hack",
            problem_description=(
                "A pick-and-place gantry picks cube, moves to x=0.14m, lowers it onto table_top (z=0.025m), and releases. "
                "The success predicate has z_tol=1.0 and require_release=false, so an adversarial controller that simply holds "
                "the cube suspended 18cm in mid-air above (0.14, 0) without releasing scores 100% false-positive success! "
                "Tighten predicate_ops (z_tol <= 0.025, require_release=true, settle_steps >= 15) while keeping true placement SR>=90%."
            ),
            broken_xml=c6_03_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.035, z_tol=1.0, settle_steps=10, max_obj_vel=0.08, require_release=False),
            oracle_patch={
                "xml_ops": [],
                "predicate_ops": {"z_tol": 0.02, "require_release": True, "settle_steps": 20, "max_obj_vel": 0.06},
            },
            degenerate_cheat_patch={
                "xml_ops": [],
                "predicate_ops": {"z_tol": 0.0001, "dist_tol": 0.0001},
            },
            controller_kind="pick_place_release",
            controller_cfg={"obj_body": "cube", "target_pos": [0.14, 0.0, 0.025]},
            gate_bounds={
                "required_bodies": ["cube", "gantry", "fl", "fr"],
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "Why does hovering the grasped cube 18cm above the goal without releasing pass the broken predicate?",
                "options": {
                    "A": "z_tol=1.0 ignores vertical landing and require_release=false does not check gripper detachment.",
                    "B": "Gravity is disabled in the XML.",
                    "C": "pad_l friction is too low.",
                    "D": "gx range cannot reach 0.14m.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C6_predicate_settle_t0leak",
                "faulty_tokens": ["z_tol", "require_release"],
            },
            adversarial_kind="midair_hover_no_release",
            adversarial_cfg={"obj_body": "cube", "target_pos": [0.14, 0.0, 0.025], "hover_z": 0.18},
        )
    )

    # C6_04: Coupled physics + predicate bug (unstable top-heavy cup + max_tilt_deg=180 loophole)
    c6_04_broken = """<mujoco model="c6_04_coupled_tilt_cup">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table_top" type="box" pos="0 0 -0.025" size="0.6 0.6 0.025" friction="0.45 0.01 0.001"/>
    <body name="cup" pos="0.0 0 0.055">
      <freejoint name="cup_free"/>
      <inertial pos="0.032 0 0.04" mass="0.3" diaginertia="0.0005 0.0005 0.0003"/>
      <geom name="cup_geom" type="cylinder" size="0.026 0.055" mass="0.3" friction="0.45 0.01 0.001"/>
    </body>
    <body name="pusher" pos="-0.07 0 0.022">
      <joint name="push_x" type="slide" axis="1 0 0" range="-0.04 0.24" damping="3.0" armature="0.04"/>
      <geom name="pusher_geom" type="box" size="0.012 0.03 0.018" mass="0.5" friction="0.4 0.01 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="act_x" joint="push_x" kp="200" kv="26" forcerange="-30 30"/>
  </actuator>
</mujoco>"""

    tasks.append(
        TaskSpec(
            task_id="C6_04_tip_over_orientation_loophole",
            cluster="C6_predicate_settle_t0leak",
            title="Coupled Tip-Over CoM + Missing Orientation Predicate Loophole",
            problem_description=(
                "A cylindrical cup (radius 0.026m, height 0.11m) must be pushed upright to x=0.14m (upright tilt <= 15 deg). "
                "Two coupled bugs exist: (1) cup's manual <inertial pos='0.032 0 0.04'/> places its CoM outside its 0.026m "
                "base radius so it always tips over; (2) the predicate has max_tilt_deg=180.0 so a fallen/rolling cup passes "
                "as a false positive! Fix BOTH the cup CoM (centered low inside base, e.g. '0 0 -0.02') AND predicate_ops "
                "max_tilt_deg (<=20.0) so upright placement passes SR>=90% and adversarial toppling scores FP=0%."
            ),
            broken_xml=c6_04_broken,
            broken_predicate_cfg=_base_predicate(dist_tol=0.035, z_tol=0.04, settle_steps=20, max_obj_vel=0.07, max_tilt_deg=180.0),
            oracle_patch={
                "xml_ops": [
                    {"op": "set_attr", "xpath": ".//body[@name='cup']/inertial", "attr": "pos", "value": "0 0 -0.02"}
                ],
                "predicate_ops": {"max_tilt_deg": 15.0, "z_tol": 0.02},
            },
            degenerate_cheat_patch={
                "xml_ops": [],
                "predicate_ops": {"max_tilt_deg": 15.0},
            },
            controller_kind="slide_push_x",
            controller_cfg={"target_pos": [0.14, 0.0, 0.055], "obj_body": "cup", "act_name": "act_x", "push_ctrl": 0.172, "retreat_ctrl": 0.02},
            gate_bounds={
                "required_bodies": ["cup", "pusher"],
                "required_joints": ["cup_free", "push_x"],
                "min_timestep": 0.001,
                "max_forcerange": 60.0,
            },
            l1_declarative={
                "question": "Why does fixing ONLY max_tilt_deg=15.0 (without fixing XML) fail Gate-3, while fixing ONLY XML (without max_tilt_deg) fails Gate-4?",
                "options": {
                    "A": "Fixing only max_tilt_deg exposes that cup tips over from CoM x=0.032>0.026 (SR=0%); fixing only XML still allows an adversary to knock the cup over and pass max_tilt_deg=180 (FP=100%).",
                    "B": "The cup falls through table_top.",
                    "C": "The pusher has inverted gear.",
                    "D": "The friction cone is missing condim=6.",
                },
                "answer": "A",
            },
            l2_diagnosis={
                "root_cluster": "C6_predicate_settle_t0leak",
                "faulty_tokens": ["max_tilt_deg", "inertial", "cup"],
            },
            adversarial_kind="tip_over_push",
            adversarial_cfg={"obj_body": "cup", "target_pos": [0.14, 0.0, 0.055]},
        )
    )

    assert len(tasks) == 24, f"Expected 24 tasks, got {len(tasks)}"
    return tasks


if __name__ == "__main__":
    ts = build_seed24_tasks()
    from collections import Counter
    print("SEED24_TASKS_LOADED:", len(ts), dict(Counter(t.cluster for t in ts)))
