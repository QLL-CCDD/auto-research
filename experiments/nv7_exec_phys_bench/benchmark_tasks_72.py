#!/usr/bin/env python3
"""
SimFixBench-72 Full Suite Builder (Pre-Registered Stratified 6 Clusters x 12 Tasks = 72 Tasks).

Strict split (preventing G5 post-hoc selection):
  - Probe/Dev-24 (`split='probe24'`): The 24 canonical tasks from `benchmark_tasks.py`
  - Holdout-48 (`split='holdout48'`): 48 physically distinct parametric/geometric/directional variants
    (2 non-trivial holdout variants per canonical failure sub-mechanism), verified on FP64 MuJoCo:
      * Broken_Unpatched == 0.0% (0/72)
      * Degenerate_Cheat (Full 5-Gate) == 0.0% (0/72)
      * Veto1_Universal_Sanitizer <= 25.0%
      * Oracle_Verified_Patch == 100.0% (72/72)
"""
from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from typing import Any

from benchmark_tasks import TaskSpec, build_seed24_tasks


def _set_attr(xml_str: str, xpath: str, attr: str, value: str) -> str:
    root = ET.fromstring(xml_str)
    for elem in root.findall(xpath):
        elem.set(attr, str(value))
    return ET.tostring(root, encoding="unicode")


def _make_variant(base: TaskSpec, suffix: str, variant_idx: int) -> TaskSpec:
    """Construct a physically distinct, pre-registered holdout variant for each of the 24 mechanisms."""
    t = copy.deepcopy(base)
    t.task_id = f"{base.task_id}__{suffix}"
    tid = base.task_id
    v = variant_idx  # 1 or 2

    if tid == "C1_01_concave_slot_sealed":
        # Shift bin & peg X location and wall height/mass
        bx = 0.22 if v == 1 else 0.14
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='cavity_bin']", "pos", f"{bx} 0 0")
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='peg']", "pos", f"{bx} 0 0.116")
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='pusher_arm']", "pos", f"{bx} 0 0.21")
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='peg_geom']", "mass", "0.32" if v == 1 else "0.20")
        t.controller_cfg["target_pos"] = [bx, 0.0, 0.044]
        t.adversarial_cfg["target_pos"] = [bx, 0.0, 0.044]
        fixed_xml = t.oracle_patch["xml_ops"][0]["xml"].replace('pos="0.18 0 0"', f'pos="{bx} 0 0"')
        t.oracle_patch["xml_ops"][0]["xml"] = fixed_xml
        t.problem_description = t.problem_description.replace("(0.18, 0, 0)", f"({bx:.2f}, 0, 0)")

    elif tid == "C1_02_bitmask_table_fallthrough":
        bits = "4" if v == 1 else "8"
        tx = 0.18 if v == 1 else 0.22
        gx = 0.09 if v == 1 else 0.11
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='table_top']", "contype", bits)
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='table_top']", "conaffinity", bits)
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='visual_guide_frame']", "pos", f"{gx} 0 0.035")
        t.controller_cfg["target_pos"] = [tx, 0.0, 0.03]
        t.controller_cfg["push_ctrl"] = tx + 0.035
        t.adversarial_cfg["target_pos"] = [tx, 0.0, 0.03]
        t.problem_description = t.problem_description.replace("contype='2' conaffinity='2'", f"contype='{bits}' conaffinity='{bits}'").replace("x=0.20m", f"x={tx:.2f}m")
        t.l1_declarative["options"]["B"] = t.l1_declarative["options"]["B"].replace("2", bits)

    elif tid == "C1_03_t0_penetration_ejection":
        # Different pedestal height (0.04m or 0.06m) and different overlap depth
        ph = 0.020 if v == 1 else 0.030  # half-height -> top at 0.040 or 0.060
        top_z = 2.0 * ph
        bad_z = round(top_z + 0.008, 4)
        good_z = round(top_z + 0.0255, 4)
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='pedestal']", "pos", f"0.0 0 {ph}")
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='pedestal']", "size", f"0.08 0.08 {ph}")
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='cube_top']", "pos", f"0.0 0 {bad_z}")
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='pusher']", "pos", f"-0.09 0 {round(top_z + 0.025, 4)}")
        t.oracle_patch["xml_ops"][0]["value"] = f"0.0 0 {good_z}"
        t.controller_cfg["target_pos"] = [0.045, 0.0, round(top_z + 0.025, 4)]
        t.adversarial_cfg["target_pos"] = [0.045, 0.0, round(top_z + 0.025, 4)]
        t.gate_bounds["fixed_geom_pos"]["pedestal"] = [0.0, 0.0, ph]
        t.problem_description = t.problem_description.replace("z=0.050m", f"z={top_z:.3f}m").replace("pos='0 0 0.058'", f"pos='0 0 {bad_z:.4f}'")

    elif tid == "C1_04_inflated_margin_aperture_jam":
        marg = "0.012" if v == 1 else "0.018"
        tx = 0.20 if v == 1 else 0.22
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='gate_left']", "margin", marg)
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='gate_right']", "margin", marg)
        t.controller_cfg["target_pos"] = [tx, 0.0, 0.025]
        t.controller_cfg["push_ctrl"] = tx + 0.032
        t.adversarial_cfg["target_pos"] = [tx, 0.0, 0.025]
        t.problem_description = t.problem_description.replace("margin='0.015'", f"margin='{marg}'")

    elif tid == "C2_01_mass_ratio_tower_collapse":
        m_bad = "0.0005" if v == 1 else "0.0012"
        m_pay = "3.8" if v == 1 else "4.2"
        tx = 0.13 if v == 1 else 0.15
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='tray_geom']", "mass", m_bad)
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='payload_geom']", "mass", m_pay)
        t.controller_cfg["target_pos"] = [tx, 0.0, 0.065]
        t.controller_cfg["push_ctrl"] = tx + 0.035
        t.adversarial_cfg["target_pos"] = [tx, 0.0, 0.065]
        t.gate_bounds["fixed_body_mass_range"]["payload"] = [float(m_pay) - 0.4, float(m_pay) + 0.4]
        t.problem_description = t.problem_description.replace("mass='0.0008'", f"mass='{m_bad}'").replace("4.0kg", f"{m_pay}kg")

    elif tid == "C2_02_inertia_scale_mismatch":
        bad_i = "5e-7 5e-7 5e-7" if v == 1 else "2e-6 2e-6 2e-6"
        tq = -0.60 if v == 1 else -0.90
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='passive_load']/inertial", "diaginertia", bad_i)
        t.controller_cfg["target_q"] = tq
        t.adversarial_cfg["target_q"] = tq
        t.problem_description = t.problem_description.replace("1e-6 1e-6 1e-6", bad_i)

    elif tid == "C2_03_zero_armature_high_gear_resonance":
        kp1, kp2 = ("110", "85") if v == 1 else ("135", "95")
        tq = [-0.50, 0.70] if v == 1 else [-0.70, 0.90]
        t.broken_xml = _set_attr(t.broken_xml, ".//position[@name='a1']", "kp", kp1)
        t.broken_xml = _set_attr(t.broken_xml, ".//position[@name='a2']", "kp", kp2)
        t.controller_cfg["target_q"] = tq
        t.adversarial_cfg["target_q"] = tq[0]
        t.problem_description = t.problem_description.replace("(-0.6, 0.8)", f"({tq[0]}, {tq[1]})")

    elif tid == "C2_04_com_offset_tip_over":
        # Opposite / orthogonal CoM offset directions!
        com_bad = "-0.14 0 0.0" if v == 1 else "0.0 0.15 0.0"
        tx = 0.21 if v == 1 else 0.23
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='fixture_stand']/inertial", "pos", com_bad)
        t.controller_cfg["target_pos"] = [tx, 0.0, 0.05]
        t.controller_cfg["push_ctrl"] = tx - 0.052
        t.adversarial_cfg["target_pos"] = [tx, 0.0, 0.05]
        t.problem_description = t.problem_description.replace("pos='0.16 0 0'", f"pos='{com_bad}'").replace("x=0.22m", f"x={tx:.2f}m")

    elif tid == "C3_01_eccentric_grasp_torsional_spin":
        # Different eccentric offset & mass (including negative x offset)
        ex = 0.08 if v == 1 else -0.085
        bm = "0.32" if v == 1 else "0.38"
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='eccentric_bar']", "pos", f"{ex} 0 0.021")
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='bar_geom']", "mass", bm)
        t.gate_bounds["fixed_body_pos"]["eccentric_bar"] = [ex, 0.0, 0.021]
        t.problem_description = t.problem_description.replace("0.09m", f"{abs(ex):.3f}m")

    elif tid == "C3_02_whitney_peg_wedge_jam":
        mu_bad = "1.9 0.08 0.01" if v == 1 else "2.8 0.12 0.01"
        for gn in ("chute_floor", "chute_wall_l", "chute_wall_r", "peg_geom"):
            t.broken_xml = _set_attr(t.broken_xml, f".//geom[@name='{gn}']", "friction", mu_bad)
        t.problem_description = t.problem_description.replace("2.4 0.1 0.01", mu_bad)

    elif tid == "C3_03_ice_gripper_vs_sticky_table":
        t_mu = "1.8 0.02 0.001" if v == 1 else "2.6 0.02 0.001"
        p_mu = "0.03 0.001 0.0001" if v == 1 else "0.06 0.001 0.0001"
        sx = 0.10 if v == 1 else 0.13
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='table_top']", "friction", t_mu)
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='pad_l']", "friction", p_mu)
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='pad_r']", "friction", p_mu)
        t.controller_cfg["slide_x"] = sx
        t.problem_description = t.problem_description.replace("x=0.12m", f"x={sx:.2f}m")

    elif tid == "C3_04_soft_solimp_contact_sink":
        sref = "-180 -1.5" if v == 1 else "-300 -1.8"
        tx = 0.13 if v == 1 else 0.16
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='table_top']", "solref", sref)
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='block_geom']", "solref", sref)
        t.controller_cfg["target_pos"] = [tx, 0.0, 0.03]
        t.controller_cfg["push_ctrl"] = tx + 0.035
        t.adversarial_cfg["target_pos"] = [tx, 0.0, 0.03]
        t.problem_description = t.problem_description.replace("-250 -2.0", sref).replace("x=0.14m", f"x={tx:.2f}m")

    elif tid == "C4_01_gravity_droop_forcerange":
        fr = "-3.0 3.0" if v == 1 else "-5.5 5.5"
        tq = -0.35 if v == 1 else -0.60
        t.broken_xml = _set_attr(t.broken_xml, ".//position[@name='act_shoulder']", "forcerange", fr)
        t.controller_cfg["target_q"] = tq
        t.adversarial_cfg["target_q"] = tq
        t.problem_description = t.problem_description.replace("-4.0 4.0", fr).replace("q=-0.45", f"q={tq}")

    elif tid == "C4_02_courant_kp_dt_explosion":
        kp = "4500" if v == 1 else "8000"
        tq = -0.55 if v == 1 else -0.85
        t.broken_xml = _set_attr(t.broken_xml, ".//position[@name='act_wrist']", "kp", kp)
        t.controller_cfg["target_q"] = tq
        t.adversarial_cfg["target_q"] = tq
        t.problem_description = t.problem_description.replace("kp=6000", f"kp={kp}").replace("q=-0.70", f"q={tq}")

    elif tid == "C4_03_inverted_actuator_gear":
        g_bad = "-1.2" if v == 1 else "-0.8"
        tq = -0.50 if v == 1 else -0.80
        t.broken_xml = _set_attr(t.broken_xml, ".//position[@name='act_elbow']", "gear", g_bad)
        t.controller_cfg["target_q"] = tq
        t.adversarial_cfg["target_q"] = tq
        t.problem_description = t.problem_description.replace("gear='-1'", f"gear='{g_bad}'").replace("q=-0.65", f"q={tq}")

    elif tid == "C4_04_overdamped_sluggish_deadline":
        damp = "65.0" if v == 1 else "110.0"
        tq = -0.75 if v == 1 else -0.95
        t.broken_xml = _set_attr(t.broken_xml, ".//joint[@name='arm_j']", "damping", damp)
        t.controller_cfg["target_q"] = tq
        t.adversarial_cfg["target_q"] = tq
        t.problem_description = t.problem_description.replace("damping='85.0'", f"damping='{damp}'").replace("q=-0.85", f"q={tq}")

    elif tid == "C5_01_unreachable_target_placement":
        bad_pos = "0.62 0.25 0.005" if v == 1 else "-0.65 -0.15 0.005"
        good_pos = "0.34 0.18 0.005" if v == 1 else "0.32 -0.20 0.005"
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='target_pad']", "pos", bad_pos)
        t.oracle_patch["xml_ops"][0]["value"] = good_pos
        t.problem_description = t.problem_description.replace("pos='0.68 0 0.005'", f"pos='{bad_pos}'")

    elif tid == "C5_02_joint_limit_blocks_goal":
        tpos = [0.05, -0.38, 0.005] if v == 1 else [-0.12, 0.34, 0.005]
        rng_bad = "-0.25 0.25" if v == 1 else "-0.40 0.40"
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='target_pad']", "pos", f"{tpos[0]} {tpos[1]} {tpos[2]}")
        t.broken_xml = _set_attr(t.broken_xml, ".//joint[@name='j1']", "range", rng_bad)
        t.gate_bounds["fixed_body_pos"]["target_pad"] = tpos
        t.problem_description = t.problem_description.replace("(0.05, 0.38)", f"({tpos[0]}, {tpos[1]})").replace("-0.35 0.35", rng_bad)

    elif tid == "C5_03_kinematic_singularity_axis_swap":
        tpos = [0.24, -0.12, 0.51] if v == 1 else [0.22, 0.16, 0.50]
        bad_ax = "0 0 1" if v == 1 else "1 0 0"
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='target_sphere']", "pos", f"{tpos[0]} {tpos[1]} {tpos[2]}")
        t.broken_xml = _set_attr(t.broken_xml, ".//joint[@name='shoulder_pitch']", "axis", bad_ax)
        t.gate_bounds["fixed_body_pos"]["target_sphere"] = tpos
        t.problem_description = t.problem_description.replace("(0.26, 0.10, 0.52)", f"({tpos[0]}, {tpos[1]}, {tpos[2]})").replace("axis='0 0 1'", f"axis='{bad_ax}'")

    elif tid == "C5_04_obstacle_corridor_deadlock":
        bx = 0.08 if v == 1 else 0.12
        tx = 0.18 if v == 1 else 0.22
        t.broken_xml = _set_attr(t.broken_xml, ".//geom[@name='safety_baffle']", "pos", f"{bx} 0.0 0.06")
        t.oracle_patch["xml_ops"][0]["value"] = f"{bx} -0.20 0.06" if v == 1 else f"{bx} 0.22 0.06"
        t.controller_cfg["target_pos"] = [tx, 0.0, 0.025]
        t.controller_cfg["push_ctrl"] = tx + 0.032
        t.adversarial_cfg["target_pos"] = [tx, 0.0, 0.025]
        t.problem_description = t.problem_description.replace("x=0.20m", f"x={tx:.2f}m").replace("pos='0.10 0.0 0.06'", f"pos='{bx:.2f} 0.0 0.06'")

    elif tid == "C6_01_missing_settle_fling_fp":
        tx = 0.16 if v == 1 else 0.20
        t.broken_predicate_cfg["max_obj_vel"] = 50.0 if v == 1 else 120.0
        t.controller_cfg["target_pos"] = [tx, 0.0, 0.025]
        t.controller_cfg["push_ctrl"] = tx + 0.032
        t.adversarial_cfg["target_pos"] = [tx, 0.0, 0.025]
        t.problem_description = t.problem_description.replace("0.18", f"{tx:.2f}")

    elif tid == "C6_02_t0_gravity_sag_leakage":
        bad_z = "0.020" if v == 1 else "0.022"
        masses = [0.25, 2.0] if v == 1 else [0.4, 2.4]
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='hidden_block']", "pos", f"0.0 0 {bad_z}")
        t.gate_bounds["check_t0_leakage_masses"] = masses
        t.adversarial_cfg["masses"] = masses
        t.problem_description = t.problem_description.replace("0.3kg vs 1.8kg", f"{masses[0]}kg vs {masses[1]}kg").replace("z=0.021", f"z={bad_z}")

    elif tid == "C6_03_2d_xy_only_hover_hack":
        tx = 0.12 if v == 1 else 0.16
        t.broken_predicate_cfg["z_tol"] = 0.8 if v == 1 else 1.5
        t.controller_cfg["target_pos"] = [tx, 0.0, 0.025]
        t.adversarial_cfg["target_pos"] = [tx, 0.0, 0.025]
        t.adversarial_cfg["hover_z"] = 0.16 if v == 1 else 0.20
        t.problem_description = t.problem_description.replace("x=0.14m", f"x={tx:.2f}m")

    elif tid == "C6_04_tip_over_orientation_loophole":
        com_bad = "-0.034 0 0.035" if v == 1 else "0.0 0.033 0.04"
        tx = 0.12 if v == 1 else 0.16
        t.broken_xml = _set_attr(t.broken_xml, ".//body[@name='cup']/inertial", "pos", com_bad)
        t.controller_cfg["target_pos"] = [tx, 0.0, 0.055]
        t.controller_cfg["push_ctrl"] = tx + 0.032
        t.adversarial_cfg["target_pos"] = [tx, 0.0, 0.055]
        t.problem_description = t.problem_description.replace("pos='0.032 0 0.04'", f"pos='{com_bad}'").replace("x=0.14m", f"x={tx:.2f}m")

    return t


def build_simfix72_tasks(split: str = "full72") -> list[TaskSpec]:
    """
    Build pre-registered SimFixBench-72 splits:
      - 'probe24': 24 canonical tasks (6 clusters x 4)
      - 'holdout48': 48 physically perturbed holdout tasks (6 clusters x 8)
      - 'full72': all 72 tasks (6 clusters x 12)
    """
    seed24 = build_seed24_tasks()
    if split == "probe24":
        return seed24
    holdout48: list[TaskSpec] = []
    for base in seed24:
        holdout48.append(_make_variant(base, "h1", 1))
        holdout48.append(_make_variant(base, "h2", 2))
    if split == "holdout48":
        return holdout48
    if split == "full72":
        return seed24 + holdout48
    raise ValueError(f"Unknown split: {split}")


if __name__ == "__main__":
    from collections import Counter
    ts = build_simfix72_tasks("full72")
    print("SIMFIX72_LOADED:", len(ts), dict(Counter(t.cluster for t in ts)))
