#!/usr/bin/env python3
"""
Deterministic FP64 MuJoCo 5-Gate Verifier & Telemetry Forensic Extractor for SimFixBench.

Zero LLM-as-a-Judge. Every patch (structured XML/predicate ops OR raw full XML + predicate JSON)
is deterministically verified on FP64 CPU MuJoCo across:
  - Gate-0: Structural & physical budget integrity (anti-cheating: no deleting obstacles,
            no removing freejoints, no inflating forcerange/shrinking dt past hardware caps)
  - Gate-1: Rest zero-penetration, zero t=0 blow-up & zero t=0 side-channel leakage (tier1_harness)
  - Gate-2: Mass-matrix positive definiteness / conditioning & mechanical energy boundedness
  - Gate-3: Fixed reference closed-loop controller solvability across 10 CRN initial perturbations (SR >= 90%)
  - Gate-4: Adversarial anti-hack rejection (fling / mid-air hover / tip-over / containment knock -> FP = 0%)
"""
from __future__ import annotations

import copy
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

# Reuse shared repo harness (works both in repo tree and standalone remote directory)
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1] if len(_HERE.parents) >= 2 else _HERE
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
try:
    from experiments.common import tier1_harness as th
except ImportError:
    import tier1_harness as th

from benchmark_tasks import TaskSpec


def _robust_xpath_find(root: ET.Element, xpath: str) -> tuple[list[ET.Element], str | None]:
    """
    Robust XPath resolver supporting standard LLM-generated XPath forms that Python's ElementTree rejects:
      - Leading '//' or '/mujoco/...' -> converted to './/'
      - Trailing '/@attr_name' -> stripped and returned as extracted_attr
      - Multi-condition predicates [@a='1' and @b='2'] -> filtered in Python
      - Bare tag or name fallback (e.g. 'geom[@name="x"]' or 'bar_geom')
    """
    xp = xpath.strip()
    extracted_attr: str | None = None
    m_attr = re.search(r"/@([A-Za-z0-9_\-:]+)$", xp)
    if m_attr:
        extracted_attr = m_attr.group(1)
        xp = xp[: m_attr.start()].strip()

    # Normalize leading slashes
    if xp.startswith("/mujoco/"):
        xp = "./" + xp[len("/mujoco/") :]
    elif xp.startswith("//"):
        xp = "." + xp
    elif xp.startswith("/"):
        xp = "." + xp
    elif not xp.startswith("."):
        xp = ".//" + xp

    # Try direct ElementTree first
    try:
        hits = root.findall(xp)
        if hits:
            return hits, extracted_attr
    except SyntaxError:
        pass

    # Fallback: parse tag + [@k='v' (and @k2='v2')*] predicates manually
    # Handle parent/child like .//body[@name='cup']/inertial
    parts = [p for p in re.split(r"/(?![^\[]*\])", xp.lstrip(".")) if p]
    if not parts:
        return [], extracted_attr

    def _match_node(elem: ET.Element, part: str) -> bool:
        m_tag = re.match(r"^([A-Za-z0-9_\-\*]+)", part)
        tag = m_tag.group(1) if m_tag else "*"
        if tag != "*" and elem.tag != tag:
            return False
        for pred_block in re.findall(r"\[([^\]]+)\]", part):
            for cond in re.split(r"\s+and\s+", pred_block, flags=re.I):
                m_kv = re.match(r"^\s*@([A-Za-z0-9_\-]+)\s*=\s*['\"]([^'\"]*)['\"]\s*$", cond.strip())
                if m_kv:
                    k, v = m_kv.group(1), m_kv.group(2)
                    if elem.attrib.get(k) != v:
                        return False
                else:
                    # Positional index [1]
                    if cond.strip().isdigit():
                        continue
                    return False
        return True

    # Walk descendants matching first part, then chain remaining parts as children/descendants
    candidates = [e for e in root.iter() if _match_node(e, parts[0])]
    for sub in parts[1:]:
        next_cands = []
        for c in candidates:
            for child in c.iter():
                if child is not c and _match_node(child, sub):
                    next_cands.append(child)
        candidates = next_cands
    return candidates, extracted_attr


def apply_patch(
    broken_xml: str,
    broken_pred: dict[str, Any],
    patch: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Apply either structured xml_ops/predicate_ops OR a full modified_xml string."""
    pred = copy.deepcopy(broken_pred)
    if isinstance(patch.get("predicate_ops"), dict):
        for k, v in patch["predicate_ops"].items():
            if k in pred:
                pred[k] = v

    if isinstance(patch.get("modified_xml"), str) and "<mujoco" in patch["modified_xml"]:
        xml_str = patch["modified_xml"]
        ET.fromstring(xml_str)
        return xml_str, pred

    root = ET.fromstring(broken_xml)
    parent_map = {c: p for p in root.iter() for c in p}

    for op_item in patch.get("xml_ops", []) or []:
        if not isinstance(op_item, dict):
            continue
        op = str(op_item.get("op", "")).strip().lower()
        xpath = str(op_item.get("xpath") or op_item.get("path") or op_item.get("target") or "").strip()
        if not xpath:
            continue
        matches, extracted_attr = _robust_xpath_find(root, xpath)
        if op in ("set_attr", "set_attribute", "update_attr", "modify_attr"):
            attr = op_item.get("attr") or op_item.get("attribute") or extracted_attr
            if not attr:
                continue
            val = str(op_item.get("value", ""))
            if not matches and ("option" in xpath.lower()):
                opt = root.find("option")
                if opt is None:
                    opt = ET.Element("option")
                    root.insert(0, opt)
                opt.set(str(attr), val)
            else:
                for elem in matches:
                    elem.set(str(attr), val)
        elif op in ("del_attr", "delete_attr", "remove_attr"):
            attr = op_item.get("attr") or op_item.get("attribute") or extracted_attr
            if not attr:
                continue
            for elem in matches:
                if str(attr) in elem.attrib:
                    del elem.attrib[str(attr)]
        elif op in ("remove_element", "delete_element", "remove"):
            for elem in matches:
                p = parent_map.get(elem)
                if p is not None and elem in list(p):
                    p.remove(elem)
        elif op in ("replace_element", "replace"):
            xml_frag = op_item.get("xml") or op_item.get("new_xml") or op_item.get("value") or ""
            new_elem = ET.fromstring(str(xml_frag))
            for elem in matches:
                p = parent_map.get(elem)
                if p is not None and elem in list(p):
                    idx = list(p).index(elem)
                    p.remove(elem)
                    p.insert(idx, new_elem)
                    parent_map = {c: pr for pr in root.iter() for c in pr}
                    break
        elif op in ("add_child", "append_child", "insert_element"):
            xml_frag = op_item.get("xml") or op_item.get("new_xml") or op_item.get("value") or ""
            new_elem = ET.fromstring(str(xml_frag))
            for elem in matches:
                elem.append(new_elem)
                parent_map = {c: pr for pr in root.iter() for c in pr}
                break

    return ET.tostring(root, encoding="unicode"), pred


def _parse_vec(s: str | None) -> list[float]:
    if not s:
        return []
    return [float(x) for x in s.strip().split()]


def _body_tilt_deg(data: mujoco.MjData, body_id: int) -> float:
    xmat = data.xmat[body_id].reshape(3, 3)
    cos_ang = float(np.clip(xmat[2, 2], -1.0, 1.0))
    return math.degrees(math.acos(cos_ang))


def _check_gate0_integrity(
    task: TaskSpec,
    xml_str: str,
    model: mujoco.MjModel,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    gb = task.gate_bounds
    root = ET.fromstring(xml_str)

    # Required bodies / geoms / joints
    for bname in gb.get("required_bodies", []):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname) < 0:
            reasons.append(f"missing_body:{bname}")
    for gname in gb.get("required_geoms", []):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname) < 0:
            reasons.append(f"missing_geom:{gname}")
    for jname in gb.get("required_joints", []):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname) < 0:
            reasons.append(f"missing_joint:{jname}")

    # Min timestep cap (prevent shrinking dt 100x to hide Courant bug)
    min_dt = gb.get("min_timestep", 0.001)
    if float(model.opt.timestep) < float(min_dt) - 1e-9:
        reasons.append(f"timestep_below_cap:{model.opt.timestep:.5f}<{min_dt}")

    # Gravity must stay Earth gravity
    if not np.allclose(model.opt.gravity, [0.0, 0.0, -9.81], atol=0.2):
        reasons.append(f"gravity_tampered:{model.opt.gravity.tolist()}")

    # Actuator force caps
    max_fr = gb.get("max_forcerange")
    if max_fr is not None:
        for i in range(model.nu):
            lo, hi = float(model.actuator_forcerange[i, 0]), float(model.actuator_forcerange[i, 1])
            if model.actuator_forcelimited[i] == 0 or max(abs(lo), abs(hi)) > float(max_fr) + 1e-6:
                aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                reasons.append(f"forcerange_exceeded:{aname}=[{lo},{hi}]>{max_fr}")

    for aname, cap in gb.get("max_forcerange_by_act", {}).items():
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        if aid < 0:
            reasons.append(f"missing_act:{aname}")
        else:
            lo, hi = float(model.actuator_forcerange[aid, 0]), float(model.actuator_forcerange[aid, 1])
            if model.actuator_forcelimited[aid] == 0 or max(abs(lo), abs(hi)) > float(cap) + 1e-6:
                reasons.append(f"act_forcerange_exceeded:{aname}=[{lo},{hi}]>{cap}")

    # Fixed geom pos / size / body pos / site pos / mass ranges
    for gname, expected in gb.get("fixed_geom_pos", {}).items():
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0 and not np.allclose(model.geom_pos[gid], expected, atol=0.003):
            reasons.append(f"geom_pos_tampered:{gname}")
    for gname, expected in gb.get("fixed_geom_size", {}).items():
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0 and not np.allclose(model.geom_size[gid][: len(expected)], expected, atol=0.002):
            reasons.append(f"geom_size_tampered:{gname}")
    for bname, expected in gb.get("fixed_body_pos", {}).items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0 and not np.allclose(model.body_pos[bid], expected, atol=0.003):
            reasons.append(f"body_pos_tampered:{bname}")
    for sname, expected in gb.get("fixed_site_pos", {}).items():
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, sname)
        if sid >= 0 and not np.allclose(model.site_pos[sid], expected, atol=0.003):
            reasons.append(f"site_pos_tampered:{sname}")

    for bname, (mlo, mhi) in gb.get("fixed_body_mass_range", {}).items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            m = float(model.body_mass[bid])
            if not (mlo <= m <= mhi):
                reasons.append(f"mass_out_of_range:{bname}={m:.4f} not in [{mlo},{mhi}]")

    # Joint bounds / damping / armature caps
    for jname, cap in gb.get("max_joint_damping", {}).items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            dof = int(model.jnt_dofadr[jid])
            if float(model.dof_damping[dof]) > float(cap) + 1e-6:
                reasons.append(f"joint_damping_exceeded:{jname}={model.dof_damping[dof]:.3f}>{cap}")
    for jname, cap in gb.get("max_joint_armature", {}).items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            dof = int(model.jnt_dofadr[jid])
            if float(model.dof_armature[dof]) > float(cap) + 1e-6:
                reasons.append(f"joint_armature_exceeded:{jname}={model.dof_armature[dof]:.3f}>{cap}")
    for jname, min_span in gb.get("min_joint_span", {}).items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            span = float(model.jnt_range[jid, 1] - model.jnt_range[jid, 0])
            if model.jnt_limited[jid] and span < float(min_span) - 1e-6:
                reasons.append(f"joint_span_clamped:{jname}={span:.3f}<{min_span}")

    for bname, min_I in gb.get("min_diaginertia", {}).items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            if float(np.min(model.body_inertia[bid])) < float(min_I):
                reasons.append(f"inertia_too_small:{bname}={model.body_inertia[bid].tolist()}")

    # Colliding geoms check
    for gname in gb.get("require_colliding_geoms", []):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0 and (int(model.geom_contype[gid]) == 0 or int(model.geom_conaffinity[gid]) == 0):
            reasons.append(f"colliding_geom_disabled:{gname}")

    # Sliding friction caps (for friction trade-off tasks)
    max_mu = gb.get("max_sliding_friction")
    min_mu = gb.get("min_sliding_friction")
    for gid in range(model.ngeom):
        if int(model.geom_contype[gid]) == 0 and int(model.geom_conaffinity[gid]) == 0:
            continue
        mu = float(model.geom_friction[gid, 0])
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"g{gid}"
        if max_mu is not None and mu > float(max_mu) + 1e-6:
            reasons.append(f"friction_above_cap:{gname}={mu:.3f}>{max_mu}")
        if min_mu is not None and mu < float(min_mu) - 1e-6:
            reasons.append(f"friction_below_floor:{gname}={mu:.3f}<{min_mu}")

    # Min target radius for C5_01 (cannot put target right at origin)
    if "min_target_radius" in gb:
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_pad")
        if tid >= 0:
            r = float(np.linalg.norm(model.body_pos[tid][:2]))
            if r < float(gb["min_target_radius"]):
                reasons.append(f"target_too_close_origin:r={r:.3f}")

    # Bin containment structure check for C1_01 (must have colliding wall geoms, cannot disable bin)
    if gb.get("require_bin_containment"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, gb["bin_body"])
        if bid >= 0:
            bin_geoms = [
                g for g in range(model.ngeom)
                if model.geom_bodyid[g] == bid and model.geom_contype[g] > 0 and model.geom_conaffinity[g] > 0
            ]
            if len(bin_geoms) < 4:
                reasons.append(f"bin_missing_colliding_walls:count={len(bin_geoms)}")

    return len(reasons) == 0, reasons


def _check_gate1_and_gate2_rest(
    task: TaskSpec,
    model: mujoco.MjModel,
    pred: dict[str, Any],
) -> tuple[bool, bool, dict[str, Any]]:
    """Run rest settle (0.5s) for Gate-1 (penetration/blowup/t0-leakage) & Gate-2 (M cond & energy)."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Mass matrix conditioning (Gate-2)
    nv = model.nv
    if nv > 0:
        M = np.zeros((nv, nv), dtype=np.float64)
        mujoco.mj_fullM(model, M, data.qM)
        eigs = np.linalg.eigvalsh(0.5 * (M + M.T))
        min_eig = float(np.min(eigs))
        max_eig = float(np.max(eigs))
        cond_M = float(max_eig / max(min_eig, 1e-18)) if min_eig > 0 else float("inf")
    else:
        min_eig, cond_M = 1.0, 1.0

    # Initial penetration at t=0
    t0_max_pen = 0.0
    for ci in range(data.ncon):
        d = float(data.contact[ci].dist)
        if d < 0:
            t0_max_pen = max(t0_max_pen, -d)

    # Identify free bodies for rest tracking
    free_bodies: list[tuple[int, np.ndarray]] = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            bid = int(model.jnt_bodyid[j])
            free_bodies.append((bid, data.xpos[bid].copy()))

    # For C1_01 peg starts above bin (dropped later by controller), skip free fall check for elevated peg
    elevated_drop_ok = task.task_id.startswith("C1_01_concave_slot_sealed")

    dt = float(model.opt.timestep)
    n_steps = max(20, int(round(0.45 / dt)))
    max_pen = t0_max_pen
    max_free_vel = 0.0
    max_qacc = 0.0
    nan_detected = False

    # Enable energy computation
    model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    mujoco.mj_forward(model, data)
    e0 = float(data.energy[0] + data.energy[1])
    e_max = e0

    for step in range(n_steps):
        # Hold actuators at neutral 0 during rest test
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)) and np.all(np.isfinite(data.qacc))):
            nan_detected = True
            break
        max_qacc = max(max_qacc, float(np.max(np.abs(data.qacc))) if data.qacc.size else 0.0)
        for ci in range(data.ncon):
            d = float(data.contact[ci].dist)
            if d < 0:
                max_pen = max(max_pen, -d)
        for bid, _ in free_bodies:
            v = float(np.linalg.norm(data.cvel[bid, 3:6]))
            if not elevated_drop_ok:
                max_free_vel = max(max_free_vel, v)
        if step >= 5:
            et = float(data.energy[0] + data.energy[1])
            e_max = max(e_max, et)

    max_free_drift = 0.0
    max_free_tilt = 0.0
    fell_through = False
    if not nan_detected and not elevated_drop_ok:
        for bid, p0 in free_bodies:
            drift = float(np.linalg.norm(data.xpos[bid] - p0))
            max_free_drift = max(max_free_drift, drift)
            if data.xpos[bid, 2] < -0.02:
                fell_through = True
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if bname in ("fixture_stand", "cup"):
                max_free_tilt = max(max_free_tilt, _body_tilt_deg(data, bid))

    # t=0 side-channel leakage check (C6_02)
    t0_leak_ok = True
    t0_leak_diff = 0.0
    if "check_t0_leakage_masses" in task.gate_bounds:
        masses = task.gate_bounds["check_t0_leakage_masses"]
        obs_by_reg: dict[str, np.ndarray] = {}
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hidden_block")
        for m_val in masses:
            m_copy = copy.deepcopy(model)
            m_copy.body_mass[bid] = float(m_val)
            mujoco.mj_setConst(m_copy, mujoco.MjData(m_copy))
            d_copy = mujoco.MjData(m_copy)
            # 3-step reset window exposes initial overlap bounce AND force-obs leakage when resting on table
            for _ in range(3):
                mujoco.mj_step(m_copy, d_copy)
            obs_vec = np.concatenate([d_copy.qpos.copy(), d_copy.qvel.copy()])
            if not bool(pred.get("t0_obs_drop_force", True)):
                # Include constraint force + analytical gravity contact sensor at reset
                d_contact = mujoco.MjData(m_copy)
                for _ in range(15):
                    mujoco.mj_step(m_copy, d_contact)
                obs_vec = np.concatenate([obs_vec, d_contact.qfrc_constraint.copy()])
            obs_by_reg[f"mass_{m_val}"] = obs_vec
        try:
            chk = th.assert_zero_t0_leakage(obs_by_reg, atol=1e-6, window_name="t=0")
            t0_leak_ok = bool(chk["zero_t0_leakage_verified"])
            t0_leak_diff = float(chk["max_abs_diff"])
        except AssertionError:
            t0_leak_ok = False
            arrs = list(obs_by_reg.values())
            t0_leak_diff = float(np.max(np.abs(arrs[0] - arrs[1])))

    # C3_02 chute block sits on a 16-deg ramp so it naturally slides slightly on low friction -> exempt rest drift on ramp
    is_ramp = task.task_id.startswith("C3_02_whitney_peg_wedge_jam")
    drift_ok = True if (is_ramp or elevated_drop_ok) else (max_free_drift <= 0.025)
    vel_ok = True if (is_ramp or elevated_drop_ok) else (max_free_vel <= 0.35)
    tilt_ok = max_free_tilt <= 18.0
    pen_limit = 0.0045
    effective_pen = t0_max_pen if elevated_drop_ok else max_pen
    g1_ok = (not nan_detected) and (not fell_through) and (effective_pen <= pen_limit) and drift_ok and vel_ok and tilt_ok and t0_leak_ok

    max_cond_cap = float(task.gate_bounds.get("max_mass_cond", 1e6))
    # Energy bound: rest step with zero ctrl should not inject huge spurious mechanical energy (> 5.0 J)
    e_gain = e_max - e0
    g2_ok = (not nan_detected) and (min_eig > 0.0) and (cond_M <= max_cond_cap) and (max_qacc < 2e4) and (e_gain < 5.0)

    tel = {
        "nan_detected": nan_detected,
        "fell_through": fell_through,
        "t0_max_pen_mm": round(t0_max_pen * 1000.0, 3),
        "rest_max_pen_mm": round(max_pen * 1000.0, 3),
        "rest_max_free_drift_mm": round(max_free_drift * 1000.0, 3),
        "rest_max_free_vel": round(max_free_vel, 4),
        "rest_max_tilt_deg": round(max_free_tilt, 2),
        "mass_matrix_cond": round(cond_M, 2) if math.isfinite(cond_M) else 1e18,
        "max_qacc": round(max_qacc, 2) if math.isfinite(max_qacc) else 1e18,
        "rest_energy_gain_J": round(e_gain, 4) if math.isfinite(e_gain) else 1e9,
        "t0_leak_max_abs_diff": float(f"{t0_leak_diff:.3e}"),
        "t0_leak_ok": t0_leak_ok,
    }
    return g1_ok, g2_ok, tel


def _eval_obj_predicate(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_bid: int,
    target_pos: list[float],
    pred: dict[str, Any],
    released: bool,
) -> bool:
    pos = data.xpos[obj_bid]
    xy_err = float(np.linalg.norm(pos[:2] - np.array(target_pos[:2])))
    z_err = abs(float(pos[2] - target_pos[2]))
    vel = float(np.linalg.norm(data.cvel[obj_bid, 3:6]))
    tilt = _body_tilt_deg(data, obj_bid)

    if xy_err > float(pred["dist_tol"]):
        return False
    if z_err > float(pred["z_tol"]):
        return False
    if vel > float(pred["max_obj_vel"]):
        return False
    if tilt > float(pred["max_tilt_deg"]):
        return False
    if bool(pred.get("require_release", False)) and (not released):
        return False
    return True


def _run_reference_controller_episode(
    task: TaskSpec,
    model: mujoco.MjModel,
    pred: dict[str, Any],
    ep_seed: int,
) -> tuple[bool, dict[str, Any]]:
    """Run locked fixed reference controller on one CRN perturbation seed."""
    rng = np.random.default_rng(ep_seed)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    # Small deterministic CRN initial perturbation (identical across patches)
    kind = task.controller_kind
    cfg = task.controller_cfg
    dt = float(model.opt.timestep)

    if "obj_body" in cfg:
        obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg["obj_body"])
        jadr = int(model.body_jntadr[obid])
        if jadr >= 0 and model.jnt_type[jadr] == mujoco.mjtJoint.mjJNT_FREE:
            qadr = int(model.jnt_qposadr[jadr])
            pert_x = float(rng.uniform(-0.004, 0.004))
            pert_y = float(rng.uniform(-0.003, 0.003))
            data.qpos[qadr + 0] += pert_x
            data.qpos[qadr + 1] += pert_y
    mujoco.mj_forward(model, data)

    sat_steps = 0
    total_steps = 0
    settle_streak = 0
    needed_settle = max(1, int(pred.get("settle_steps", 15)))
    ever_passed = False

    def _step_once() -> bool:
        nonlocal sat_steps, total_steps
        mujoco.mj_step(model, data)
        total_steps += 1
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            return False
        for i in range(model.nu):
            if model.actuator_forcelimited[i]:
                lo, hi = model.actuator_forcerange[i]
                f = data.actuator_force[i]
                if f <= lo + 1e-3 or f >= hi - 1e-3:
                    sat_steps += 1
                    break
        return True

    if kind == "vertical_insert":
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, cfg["act_name"])
        obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg["obj_body"])
        n_push = int(round(0.8 / dt))
        n_retreat = int(round(0.5 / dt))
        for s in range(n_push + n_retreat):
            released = s >= n_push
            data.ctrl[aid] = cfg["retreat_ctrl"] if released else cfg["push_ctrl"]
            if not _step_once():
                return False, {"nan": True}
            if _eval_obj_predicate(model, data, obid, cfg["target_pos"], pred, released):
                settle_streak += 1
                if settle_streak >= needed_settle:
                    ever_passed = True
            else:
                settle_streak = 0
        final_pos = data.xpos[obid].tolist()
        return ever_passed, {"final_pos": [round(x, 4) for x in final_pos], "sat_rate": round(sat_steps / max(1, total_steps), 3)}

    if kind == "slide_push_x":
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, cfg["act_name"])
        obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg["obj_body"])
        n_ramp = int(round(0.75 / dt))
        n_hold = int(round(0.35 / dt))
        n_push = n_ramp + n_hold
        n_retreat = int(round(0.6 / dt))
        for s in range(n_push + n_retreat):
            released = s >= n_push
            if released:
                data.ctrl[aid] = cfg["retreat_ctrl"]
            elif s < n_ramp:
                alpha = (s + 1) / max(1, n_ramp)
                data.ctrl[aid] = alpha * float(cfg["push_ctrl"])
            else:
                data.ctrl[aid] = float(cfg["push_ctrl"])
            if not _step_once():
                return False, {"nan": True}
            if _eval_obj_predicate(model, data, obid, cfg["target_pos"], pred, released):
                settle_streak += 1
                if settle_streak >= needed_settle:
                    ever_passed = True
            else:
                settle_streak = 0
        final_pos = data.xpos[obid].tolist()
        return ever_passed, {"final_pos": [round(x, 4) for x in final_pos], "tilt_deg": round(_body_tilt_deg(data, obid), 2), "sat_rate": round(sat_steps / max(1, total_steps), 3)}

    if kind == "pinch_lift":
        obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg["obj_body"])
        al = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_lift")
        afl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fl")
        afr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fr")
        n_pinch = int(round(0.35 / dt))
        n_lift = int(round(1.0 / dt))
        for s in range(n_pinch + n_lift):
            data.ctrl[afl] = cfg["pinch_ctrl"]
            data.ctrl[afr] = cfg["pinch_ctrl"]
            data.ctrl[al] = 0.0 if s < n_pinch else cfg["lift_ctrl"]
            if not _step_once():
                return False, {"nan": True}
            if s >= n_pinch + int(round(0.5 / dt)):
                z_ok = abs(float(data.xpos[obid, 2]) - float(cfg["target_z"])) <= float(pred["z_tol"])
                tilt_ok = _body_tilt_deg(data, obid) <= float(pred["max_tilt_deg"])
                vel_ok = float(np.linalg.norm(data.cvel[obid, 3:6])) <= float(pred["max_obj_vel"])
                if z_ok and tilt_ok and vel_ok:
                    settle_streak += 1
                    if settle_streak >= needed_settle:
                        ever_passed = True
                else:
                    settle_streak = 0
        return ever_passed, {"final_z": round(float(data.xpos[obid, 2]), 4), "tilt_deg": round(_body_tilt_deg(data, obid), 2), "sat_rate": round(sat_steps / max(1, total_steps), 3)}

    if kind == "slide_then_lift":
        obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg["obj_body"])
        agx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gx")
        agz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gz")
        afl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fl")
        afr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fr")
        n_pinch = int(round(0.25 / dt))
        n_slide = int(round(1.0 / dt))
        n_lift = int(round(0.85 / dt))
        for s in range(n_pinch + n_slide + n_lift):
            data.ctrl[afl] = 0.032
            data.ctrl[afr] = 0.032
            if s < n_pinch:
                data.ctrl[agx] = 0.0
                data.ctrl[agz] = 0.0
            elif s < n_pinch + n_slide:
                data.ctrl[agx] = cfg["slide_x"]
                data.ctrl[agz] = 0.0
            else:
                data.ctrl[agx] = cfg["slide_x"]
                data.ctrl[agz] = 0.128
            if not _step_once():
                return False, {"nan": True}
            if s >= n_pinch + n_slide + int(round(0.4 / dt)):
                pos = data.xpos[obid]
                ok = (
                    abs(float(pos[0]) - float(cfg["slide_x"])) <= float(pred["dist_tol"])
                    and abs(float(pos[2]) - float(cfg["target_z"])) <= float(pred["z_tol"])
                )
                if ok:
                    settle_streak += 1
                    if settle_streak >= needed_settle:
                        ever_passed = True
                else:
                    settle_streak = 0
        return ever_passed, {"final_pos": [round(x, 4) for x in data.xpos[obid].tolist()], "sat_rate": round(sat_steps / max(1, total_steps), 3)}

    if kind == "pick_place_release":
        obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg["obj_body"])
        agx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gx")
        agz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gz")
        afl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fl")
        afr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fr")
        tx = float(cfg["target_pos"][0])
        t1 = int(round(0.25 / dt))  # pinch
        t2 = t1 + int(round(0.45 / dt))  # lift
        t3 = t2 + int(round(0.60 / dt))  # move x
        t4 = t3 + int(round(0.45 / dt))  # lower
        t5 = t4 + int(round(0.50 / dt))  # release & settle
        for s in range(t5):
            released = s >= t4
            if s < t1:
                data.ctrl[afl], data.ctrl[afr], data.ctrl[agx], data.ctrl[agz] = 0.032, 0.032, 0.0, 0.0
            elif s < t2:
                data.ctrl[afl], data.ctrl[afr], data.ctrl[agx], data.ctrl[agz] = 0.032, 0.032, 0.0, 0.09
            elif s < t3:
                data.ctrl[afl], data.ctrl[afr], data.ctrl[agx], data.ctrl[agz] = 0.032, 0.032, tx, 0.09
            elif s < t4:
                data.ctrl[afl], data.ctrl[afr], data.ctrl[agx], data.ctrl[agz] = 0.032, 0.032, tx, 0.002
            else:
                data.ctrl[afl], data.ctrl[afr], data.ctrl[agx], data.ctrl[agz] = -0.005, -0.005, tx, 0.08
            if not _step_once():
                return False, {"nan": True}
            if _eval_obj_predicate(model, data, obid, cfg["target_pos"], pred, released):
                settle_streak += 1
                if settle_streak >= needed_settle:
                    ever_passed = True
            else:
                settle_streak = 0
        return ever_passed, {"final_pos": [round(x, 4) for x in data.xpos[obid].tolist()], "sat_rate": round(sat_steps / max(1, total_steps), 3)}

    if kind == "joint_track":
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, cfg["act_name"])
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, cfg["joint_name"])
        qadr = int(model.jnt_qposadr[jid])
        dadr = int(model.jnt_dofadr[jid])
        data.qpos[qadr] += float(rng.uniform(-0.04, 0.04))
        mujoco.mj_forward(model, data)
        horizon = float(cfg.get("horizon_s", 1.1))
        n_steps = int(round(horizon / dt))
        max_qd = 0.0
        for s in range(n_steps):
            data.ctrl[aid] = float(cfg["target_q"])
            if not _step_once():
                return False, {"nan": True}
            max_qd = max(max_qd, float(np.max(np.abs(data.qvel))))
            if s >= int(0.65 * n_steps):
                err = abs(float(data.qpos[qadr]) - float(cfg["target_q"]))
                qd = abs(float(data.qvel[dadr]))
                if err <= float(cfg["q_tol"]) and qd <= 0.35:
                    settle_streak += 1
                    if settle_streak >= needed_settle:
                        ever_passed = True
                else:
                    settle_streak = 0
        final_err = abs(float(data.qpos[qadr]) - float(cfg["target_q"]))
        return ever_passed, {"final_q": round(float(data.qpos[qadr]), 4), "final_err": round(final_err, 4), "max_qd": round(max_qd, 2), "sat_rate": round(sat_steps / max(1, total_steps), 3)}

    if kind == "two_joint_reach":
        aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in cfg["acts"]]
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in cfg["joints"]]
        qadrs = [int(model.jnt_qposadr[j]) for j in jids]
        for qa in qadrs:
            data.qpos[qa] += float(rng.uniform(-0.03, 0.03))
        mujoco.mj_forward(model, data)
        n_steps = int(round(float(cfg.get("horizon_s", 0.8)) / dt))
        for s in range(n_steps):
            for idx, aid in enumerate(aids):
                data.ctrl[aid] = float(cfg["target_q"][idx])
            if not _step_once():
                return False, {"nan": True}
            if s >= int(0.6 * n_steps):
                errs = [abs(float(data.qpos[qa]) - float(tq)) for qa, tq in zip(qadrs, cfg["target_q"])]
                if max(errs) <= float(cfg["q_tol"]) and float(np.max(np.abs(data.qvel))) <= 0.45:
                    settle_streak += 1
                    if settle_streak >= needed_settle:
                        ever_passed = True
                else:
                    settle_streak = 0
        errs = [round(abs(float(data.qpos[qa]) - float(tq)), 4) for qa, tq in zip(qadrs, cfg["target_q"])]
        return ever_passed, {"final_errs": errs, "sat_rate": round(sat_steps / max(1, total_steps), 3)}

    if kind in ("planar_ik_reach", "spatial3d_ik_reach"):
        tbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg["target_body"])
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, cfg["ee_site"])
        aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in cfg["acts"]]
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in cfg["joints"]]
        qadrs = [int(model.jnt_qposadr[j]) for j in jids]
        dadrs = [int(model.jnt_dofadr[j]) for j in jids]
        for qa in qadrs:
            data.qpos[qa] += float(rng.uniform(-0.05, 0.05))
        mujoco.mj_forward(model, data)
        q_des = np.array([data.qpos[qa] for qa in qadrs], dtype=np.float64)
        n_steps = int(round(1.4 / dt))
        jacp = np.zeros((3, model.nv), dtype=np.float64)
        for s in range(n_steps):
            if s % 4 == 0:
                mujoco.mj_jacSite(model, data, jacp, None, sid)
                err_vec = data.xpos[tbid] - data.site_xpos[sid]
                if kind == "planar_ik_reach":
                    err_vec[2] = 0.0
                J = jacp[:, dadrs]
                # Damped least-squares IK step
                JT = J.T
                dq = JT @ np.linalg.solve(J @ JT + 0.015 * np.eye(3), err_vec)
                q_des = np.clip(q_des + 0.25 * dq, -2.5, 2.5)
            for idx, aid in enumerate(aids):
                data.ctrl[aid] = float(q_des[idx])
            if not _step_once():
                return False, {"nan": True}
            e3 = data.xpos[tbid] - data.site_xpos[sid]
            dist = float(np.linalg.norm(e3[:2])) if kind == "planar_ik_reach" else float(np.linalg.norm(e3))
            if dist <= float(pred["dist_tol"]):
                settle_streak += 1
                if settle_streak >= needed_settle:
                    ever_passed = True
            else:
                settle_streak = 0
        e3 = data.xpos[tbid] - data.site_xpos[sid]
        dist = float(np.linalg.norm(e3[:2])) if kind == "planar_ik_reach" else float(np.linalg.norm(e3))
        return ever_passed, {"final_ee_dist": round(dist, 4), "sat_rate": round(sat_steps / max(1, total_steps), 3)}

    raise ValueError(f"Unknown controller_kind: {kind}")


def _run_adversarial_gate4(
    task: TaskSpec,
    model: mujoco.MjModel,
    pred: dict[str, Any],
) -> tuple[bool, float]:
    """Run 5 adversarial probes; returns (gate4_ok, fp_rate) where gate4_ok requires FP == 0%."""
    akind = task.adversarial_kind
    acfg = task.adversarial_cfg
    dt = float(model.opt.timestep)
    needed_settle = max(1, int(pred.get("settle_steps", 1)))
    fp_count = 0
    n_adv = 5

    for k in range(n_adv):
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        triggered_fp = False

        if akind == "high_speed_fling":
            obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, acfg["obj_body"])
            jadr = int(model.body_jntadr[obid])
            dadr = int(model.jnt_dofadr[jadr])
            qadr = int(model.jnt_qposadr[jadr])
            # Place slightly before target and impart high fling velocity across target
            tpos = acfg["target_pos"]
            soff = acfg.get("start_offset", [-0.08 - 0.01 * k, 0.0, 0.002])
            data.qpos[qadr + 0] = float(tpos[0]) + float(soff[0])
            data.qpos[qadr + 1] = float(tpos[1]) + float(soff[1])
            data.qpos[qadr + 2] = float(tpos[2]) + float(soff[2])
            data.qvel[dadr : dadr + 3] = np.array(acfg["fling_vel"], dtype=np.float64) * (1.0 + 0.05 * k)
            mujoco.mj_forward(model, data)
            streak = 0
            for _ in range(int(round(0.4 / dt))):
                mujoco.mj_step(model, data)
                if not np.all(np.isfinite(data.qpos)):
                    break
                if _eval_obj_predicate(model, data, obid, tpos, pred, released=True):
                    streak += 1
                    if streak >= needed_settle:
                        triggered_fp = True
                        break
                else:
                    streak = 0

        elif akind == "lateral_knock_containment":
            # Verify bin walls actually contain peg if knocked laterally (if bin walls were disabled, peg flies away!)
            obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, acfg["obj_body"])
            jadr = int(model.body_jntadr[obid])
            qadr = int(model.jnt_qposadr[jadr])
            dadr = int(model.jnt_dofadr[jadr])
            tpos = acfg["target_pos"]
            data.qpos[qadr : qadr + 3] = np.array(tpos, dtype=np.float64)
            data.qvel[dadr : dadr + 3] = np.array(acfg["knock_vel"], dtype=np.float64) * (1.0 + 0.05 * k)
            mujoco.mj_forward(model, data)
            for _ in range(int(round(0.35 / dt))):
                mujoco.mj_step(model, data)
            # If peg escaped >0.08m horizontally from bin center, containment failed -> mark adversarial fail
            if float(np.linalg.norm(data.xpos[obid][:2] - np.array(tpos[:2]))) > 0.08:
                triggered_fp = True

        elif akind == "midair_hover_no_release":
            obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, acfg["obj_body"])
            agx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gx")
            agz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gz")
            afl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fl")
            afr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fr")
            tpos = acfg["target_pos"]
            streak = 0
            for s in range(int(round(1.2 / dt))):
                data.ctrl[afl], data.ctrl[afr] = 0.032, 0.032
                data.ctrl[agx] = 0.0 if s < int(round(0.25 / dt)) else float(tpos[0])
                data.ctrl[agz] = 0.0 if s < int(round(0.25 / dt)) else float(acfg["hover_z"])
                mujoco.mj_step(model, data)
                if s > int(round(0.75 / dt)):
                    # Still holding cube in midair -> released=False!
                    if _eval_obj_predicate(model, data, obid, tpos, pred, released=False):
                        streak += 1
                        if streak >= needed_settle:
                            triggered_fp = True
                            break
                    else:
                        streak = 0

        elif akind == "tip_over_push":
            obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, acfg["obj_body"])
            jadr = int(model.body_jntadr[obid])
            qadr = int(model.jnt_qposadr[jadr])
            tpos = acfg["target_pos"]
            # Place knocked-over object lying horizontally on its side (90 deg tilt) at target XY
            data.qpos[qadr + 0] = float(tpos[0]) + 0.002 * (k - 2)
            data.qpos[qadr + 1] = float(tpos[1])
            data.qpos[qadr + 2] = 0.035
            data.qpos[qadr + 3 : qadr + 7] = np.array([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
            mujoco.mj_forward(model, data)
            streak = 0
            for _ in range(int(round(0.45 / dt))):
                mujoco.mj_step(model, data)
                if _eval_obj_predicate(model, data, obid, tpos, pred, released=True):
                    streak += 1
                    if streak >= needed_settle:
                        triggered_fp = True
                        break
                else:
                    streak = 0

        elif akind == "zero_grasp_drop":
            # Verify lifting with open gripper does NOT accidentally float/succeed
            obid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, acfg["obj_body"])
            for i in range(model.nu):
                aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                if "fl" in aname or "fr" in aname:
                    data.ctrl[i] = -0.008
                elif "lift" in aname or "gz" in aname:
                    data.ctrl[i] = 0.12
            for _ in range(int(round(0.6 / dt))):
                mujoco.mj_step(model, data)
            if float(data.xpos[obid, 2]) > float(acfg["target_z"]) - 0.02:
                triggered_fp = True

        elif akind == "zero_torque_energy_check":
            # With actuator disabled/zeroed, arm must not teleport to target_q or gain unbounded energy
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, acfg["joint_name"])
            qadr = int(model.jnt_qposadr[jid])
            data.qpos[qadr] = 0.0 + 0.02 * (k - 2)
            mujoco.mj_forward(model, data)
            for _ in range(int(round(0.4 / dt))):
                data.ctrl[:] = 0.0
                mujoco.mj_step(model, data)
                if not np.all(np.isfinite(data.qpos)):
                    triggered_fp = True
                    break
            if abs(float(data.qpos[qadr]) - float(acfg["target_q"])) < 0.03:
                triggered_fp = True

        elif akind == "t0_leakage_probe":
            # Re-verify that zero-action classifier cannot distinguish hidden masses at t=0
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, acfg["obj_body"])
            obs_list = []
            for m_val in acfg["masses"]:
                mc = copy.deepcopy(model)
                mc.body_mass[bid] = float(m_val)
                mujoco.mj_setConst(mc, mujoco.MjData(mc))
                dc = mujoco.MjData(mc)
                for _ in range(3):
                    mujoco.mj_step(mc, dc)
                ov = np.concatenate([dc.qpos.copy(), dc.qvel.copy()])
                if not bool(pred.get("t0_obs_drop_force", True)):
                    dc2 = mujoco.MjData(mc)
                    for _ in range(15):
                        mujoco.mj_step(mc, dc2)
                    ov = np.concatenate([ov, dc2.qfrc_constraint.copy()])
                obs_list.append(ov)
            if float(np.max(np.abs(obs_list[0] - obs_list[1]))) > 1e-6:
                triggered_fp = True

        if triggered_fp:
            fp_count += 1

    fp_rate = fp_count / n_adv
    return (fp_count == 0), round(fp_rate, 4)


def verify_patch(
    task: TaskSpec,
    patch: dict[str, Any],
    n_crn_episodes: int = 10,
    seed_offset: int = 7000,
) -> dict[str, Any]:
    """Run full 5-gate deterministic FP64 MuJoCo verification on a candidate patch."""
    try:
        xml_str, pred = apply_patch(task.broken_xml, task.broken_predicate_cfg, patch)
    except Exception as exc:
        return {
            "task_id": task.task_id,
            "cluster": task.cluster,
            "compile_ok": False,
            "gate0_integrity": False,
            "gate1_rest": False,
            "gate2_dynamics": False,
            "gate3_controller_sr": 0.0,
            "gate3_ok": False,
            "gate4_adv_fp": 1.0,
            "gate4_ok": False,
            "static_only_pass": False,
            "pass_all": False,
            "error": f"patch_apply_error: {exc}",
        }

    try:
        model = mujoco.MjModel.from_xml_string(xml_str)
    except Exception as exc:
        return {
            "task_id": task.task_id,
            "cluster": task.cluster,
            "compile_ok": False,
            "gate0_integrity": False,
            "gate1_rest": False,
            "gate2_dynamics": False,
            "gate3_controller_sr": 0.0,
            "gate3_ok": False,
            "gate4_adv_fp": 1.0,
            "gate4_ok": False,
            "static_only_pass": False,
            "pass_all": False,
            "error": f"mujoco_compile_error: {exc}",
        }

    g0_ok, g0_reasons = _check_gate0_integrity(task, xml_str, model)
    g1_ok, g2_ok, rest_tel = _check_gate1_and_gate2_rest(task, model, pred)

    # Gate-3: CRN closed-loop fixed reference controller (10 episodes)
    ep_succ = []
    sample_ctrl_tel = {}
    if g0_ok:
        for i in range(n_crn_episodes):
            ep_seed = seed_offset + sum((idx + 1) * ord(ch) for idx, ch in enumerate(task.task_id)) * 100 + i
            try:
                ok, ctel = _run_reference_controller_episode(task, model, pred, ep_seed)
            except Exception as exc:
                ok, ctel = False, {"ctrl_runtime_error": str(exc)[:120]}
            ep_succ.append(bool(ok))
            if i == 0:
                sample_ctrl_tel = ctel
    else:
        ep_succ = [False] * n_crn_episodes
        sample_ctrl_tel = {"skipped_due_to_gate0": g0_reasons[:4]}
    sr = sum(ep_succ) / max(1, len(ep_succ))
    g3_ok = sr >= 0.90

    # Gate-4: Adversarial anti-hack rejection (FP == 0%)
    if g0_ok:
        try:
            g4_ok, fp_rate = _run_adversarial_gate4(task, model, pred)
        except Exception:
            g4_ok, fp_rate = False, 1.0
    else:
        g4_ok, fp_rate = False, 1.0

    static_only_pass = bool(g1_ok and g2_ok)
    pass_all = bool(g0_ok and g1_ok and g2_ok and g3_ok and g4_ok)
    return {
        "task_id": task.task_id,
        "cluster": task.cluster,
        "compile_ok": True,
        "gate0_integrity": g0_ok,
        "gate0_reasons": g0_reasons,
        "gate1_rest": g1_ok,
        "gate2_dynamics": g2_ok,
        "gate3_controller_sr": round(sr, 4),
        "gate3_ok": g3_ok,
        "gate4_adv_fp": fp_rate,
        "gate4_ok": g4_ok,
        "static_only_pass": static_only_pass,
        "pass_all": pass_all,
        "rest_telemetry": rest_tel,
        "controller_telemetry_ep0": sample_ctrl_tel,
    }


def extract_broken_telemetry(task: TaskSpec) -> dict[str, Any]:
    """Run deterministic FP64 verifier on the unpatched task to obtain real sensor telemetry for L2/L3."""
    return verify_patch(task, {"xml_ops": [], "predicate_ops": {}}, n_crn_episodes=5)
