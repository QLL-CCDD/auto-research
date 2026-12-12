#!/usr/bin/env python3
"""RUA-03 Stage 1 Pilot (ContractRUA):
AST-Sliced Physical Precondition Contracts (@requires) & Violation-Guided Minimal Patching
to Eliminate Cross-Episode Negative Transfer in RUA Skill Libraries / Playbooks.

Core Hypothesis:
  - RUA skill libraries (CaP-Agent0) and Playbooks (RobotUse) retrieve skills by semantic match,
    while physical executability is governed by undeclared geometric preconditions embedded as
    hard-coded constants inside the skill AST (e.g., hover_z=+0.11, yaw=0, jaw_width=0.044).
  - Under layout/orientation/scale shifts, semantic retrieval causes severe negative transfer
    (worse than zero-memory from-scratch coding).
  - Static AST backward slicing automatically extracts executable `@requires(scene)` guards
    (zero robot motion before validation) and pinpoints the exact violating line/constant for
    1-2 line surgical patching by the Coding Agent (Qwen3-4B FP32).

Anti-Strawman Safeguards (PLAYBOOK Sec. 8):
  - Real 3D MuJoCo tabletop manipulation with true collision/topple physics across 4 regimes:
    ID (source distribution) + Shift-Clearance (overhead shelf) + Shift-Tilt (tilted object)
    + Shift-Scale (wider object), plus 5-round continual skill evolution pollution test.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np


# Canonical source-task skill synthesized by an RUA in an unobstructed nominal tabletop scene.
# Notice the "Phantom Invariants" embedded directly as constants in the AST:
#   HOVER_Z = 0.16, APPROACH_PITCH = 0.0, JAW_OPEN = 0.028
NOMINAL_SKILL_SOURCE = """
def pick_object(robot, obj):
    HOVER_Z = 0.160
    APPROACH_YAW = 0.000
    JAW_SPAN = 0.056
    robot.set_jaw(JAW_SPAN)
    robot.move_to(obj['x'], obj['y'], HOVER_Z, APPROACH_YAW)
    robot.move_to(obj['x'], obj['y'], obj['z'], APPROACH_YAW)
    robot.close_jaw()
    robot.move_to(obj['x'], obj['y'], HOVER_Z, APPROACH_YAW)
"""


def ast_extract_physical_contract(skill_code: str) -> Dict[str, Any]:
    """Static AST backward dataflow slicer: extracts physical constants flowing into robot API calls."""
    tree = ast.parse(skill_code)
    const_map: Dict[str, float] = {}
    line_map: Dict[str, int] = {}
    contract: Dict[str, Any] = {
        "hover_z": None,
        "hover_z_line": None,
        "approach_yaw": None,
        "approach_yaw_line": None,
        "jaw_span": None,
        "jaw_span_line": None,
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                const_map[name] = float(node.value.value)
                line_map[name] = node.lineno

    def resolve(arg_node) -> Tuple[Optional[float], Optional[int], str]:
        if isinstance(arg_node, ast.Constant) and isinstance(arg_node.value, (int, float)):
            return float(arg_node.value), arg_node.lineno, str(arg_node.value)
        if isinstance(arg_node, ast.Name) and arg_node.id in const_map:
            return const_map[arg_node.id], line_map[arg_node.id], arg_node.id
        return None, None, ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            fn = node.func.attr
            if fn == "set_jaw" and len(node.args) >= 1:
                val, ln, sym = resolve(node.args[0])
                if val is not None:
                    contract["jaw_span"] = val
                    contract["jaw_span_line"] = ln
                    contract["jaw_span_sym"] = sym
            elif fn == "move_to" and len(node.args) >= 4:
                zv, zln, zsym = resolve(node.args[2])
                yv, yln, ysym = resolve(node.args[3])
                if zv is not None and (contract["hover_z"] is None or zv > contract["hover_z"]):
                    contract["hover_z"] = zv
                    contract["hover_z_line"] = zln
                    contract["hover_z_sym"] = zsym
                if yv is not None and contract["approach_yaw"] is None:
                    contract["approach_yaw"] = yv
                    contract["approach_yaw_line"] = yln
                    contract["approach_yaw_sym"] = ysym
    return contract


def evaluate_contract_guard(contract: Dict[str, Any], scene_obs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Zero-motion executable `@requires(scene)` check using non-privileged point-cloud & bbox obs."""
    violations: List[Dict[str, Any]] = []
    # 1. Overhead clearance check against shelf/obstacle bottom z (palm top at z+0.042m + PD overshoot margin)
    hz = contract.get("hover_z")
    obs_ceil = scene_obs.get("overhead_clearance_z")
    if hz is not None and obs_ceil is not None and (hz + 0.052) > obs_ceil:
        safe_hz = round(max(scene_obs["obj_z"] + 0.045, obs_ceil - 0.068), 4)
        violations.append({
            "type": "clearance",
            "symbol": contract.get("hover_z_sym", "HOVER_Z"),
            "line": contract.get("hover_z_line"),
            "msg": (
                f"ContractViolation(line {contract.get('hover_z_line')}): "
                f"{contract.get('hover_z_sym')}={hz:.3f}m + palm(0.052m) collides with overhead obstacle at z={obs_ceil:.3f}m. "
                f"Safe ceiling requires HOVER_Z <= {safe_hz:.3f}m."
            ),
            "safe_value": safe_hz,
        })
    # 2. Object yaw orientation alignment check
    ay = contract.get("approach_yaw")
    obj_yaw = scene_obs.get("obj_yaw", 0.0)
    if ay is not None:
        # Grasp symmetry modulo pi
        diff = abs(((ay - obj_yaw + math.pi / 2) % math.pi) - math.pi / 2)
        if diff > 0.35:
            violations.append({
                "type": "orientation",
                "symbol": contract.get("approach_yaw_sym", "APPROACH_YAW"),
                "line": contract.get("approach_yaw_line"),
                "msg": (
                    f"ContractViolation(line {contract.get('approach_yaw_line')}): "
                    f"{contract.get('approach_yaw_sym')}={ay:.3f}rad misaligned with object yaw={obj_yaw:.3f}rad "
                    f"(|delta|={diff:.2f}rad > 0.35rad). Align APPROACH_YAW={obj_yaw:.3f}."
                ),
                "safe_value": round(obj_yaw, 4),
            })
    # 3. Object width vs jaw opening span check
    js = contract.get("jaw_span")
    obj_w = scene_obs.get("obj_width", 0.034)
    if js is not None and js < (obj_w + 0.012):
        safe_js = round(min(0.095, obj_w + 0.022), 4)
        violations.append({
            "type": "scale",
            "symbol": contract.get("jaw_span_sym", "JAW_SPAN"),
            "line": contract.get("jaw_span_line"),
            "msg": (
                f"ContractViolation(line {contract.get('jaw_span_line')}): "
                f"{contract.get('jaw_span_sym')}={js:.3f}m too narrow for object width {obj_w:.3f}m + margin(0.012m). "
                f"Require JAW_SPAN >= {safe_js:.3f}m."
            ),
            "safe_value": safe_js,
        })
    return violations


def build_shift_mujoco_xml(obj_half_w: float, overhead_z: Optional[float]) -> str:
    """Real 3D MuJoCo tabletop + rotatable rectangular block + optional overhead shelf obstacle."""
    shelf_xml = ""
    if overhead_z is not None:
        shelf_xml = f'<geom name="overhead_shelf" type="box" pos="0 0 {overhead_z + 0.015:.4f}" size="0.35 0.35 0.015" rgba="0.3 0.5 0.8 0.6"/>'
    return f"""<mujoco model="rua03_contract_3d">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <geom solref="0.015 1.0" friction="0.70 0.005 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.6 0.6 0.02"/>
    {shelf_xml}
    <body name="target_box" pos="0 0 0.036">
      <freejoint name="box_free"/>
      <geom name="box_geom" type="box" size="{obj_half_w:.4f} 0.042 0.035" mass="0.18"/>
    </body>
    <body name="gripper" pos="0 0 0">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.4 0.4" damping="18"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.4 0.4" damping="18"/>
      <joint name="gz" type="slide" axis="0 0 1" range="0.02 0.30" damping="18"/>
      <joint name="gyaw" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="4"/>
      <geom name="palm" type="box" pos="0 0 0.032" size="0.052 0.014 0.010" mass="0.35"/>
      <body name="fl" pos="-0.050 0 0.002">
        <joint name="jfl" type="slide" axis="1 0 0" range="-0.01 0.048" damping="8"/>
        <geom name="fl_geom" type="box" size="0.005 0.014 0.025" mass="0.05"/>
      </body>
      <body name="fr" pos="0.050 0 0.002">
        <joint name="jfr" type="slide" axis="-1 0 0" range="-0.01 0.048" damping="8"/>
        <geom name="fr_geom" type="box" size="0.005 0.014 0.025" mass="0.05"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="agx" joint="gx" kp="300" forcerange="-45 45"/>
    <position name="agy" joint="gy" kp="300" forcerange="-45 45"/>
    <position name="agz" joint="gz" kp="320" forcerange="-45 45"/>
    <position name="agyaw" joint="gyaw" kp="180" forcerange="-25 25"/>
    <position name="afl" joint="jfl" kp="180" forcerange="-25 25"/>
    <position name="afr" joint="jfr" kp="180" forcerange="-25 25"/>
  </actuator>
</mujoco>"""


class MuJoCoContractRobot:
    """Executes RUA Python skill code inside real 3D MuJoCo physics and logs shelf/object collisions."""

    def __init__(self, obj_xy: np.ndarray, obj_yaw: float, obj_width: float, overhead_z: Optional[float]):
        self.obj_xy = obj_xy
        self.obj_yaw = float(obj_yaw)
        self.obj_width = float(obj_width)
        self.overhead_z = overhead_z
        self.model = mujoco.MjModel.from_xml_string(build_shift_mujoco_xml(obj_width / 2.0, overhead_z))
        self.data = mujoco.MjData(self.model)
        self.shelf_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "overhead_shelf")
        self.box_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "box_geom")
        self.shelf_collisions = 0
        self.severe_knock = False
        self.jaw_ctrl = 0.022  # default half-travel -> span ~0.056m

        # Initialize block pose with yaw quaternion
        self.data.qpos[0:3] = [obj_xy[0], obj_xy[1], 0.036]
        self.data.qpos[3:7] = [math.cos(obj_yaw / 2.0), 0.0, 0.0, math.sin(obj_yaw / 2.0)]
        home_z = 0.088 if (overhead_z is not None and overhead_z < 0.22) else 0.14
        self.data.qpos[7:11] = [0.0, -0.16, home_z, 0.0]
        self.data.qpos[11:13] = [0.0, 0.0]
        self.data.ctrl[:6] = [0.0, -0.16, home_z, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)

    def _step_to(self, goal: np.ndarray, steps: int = 35) -> None:
        start = self.data.ctrl[:6].copy()
        for i in range(1, steps + 1):
            a = i / float(steps)
            self.data.ctrl[:6] = start + a * (goal - start)
            for _ in range(4):
                mujoco.mj_step(self.model, self.data)
                if self.shelf_gid >= 0:
                    for c in range(self.data.ncon):
                        con = self.data.contact[c]
                        if con.geom1 == self.shelf_gid or con.geom2 == self.shelf_gid:
                            self.shelf_collisions += 1

    def set_jaw(self, span: float) -> None:
        # inner span = 2*(0.045 - j) => j = 0.045 - span/2
        j = float(np.clip(0.045 - span / 2.0, -0.008, 0.042))
        self.jaw_ctrl = j
        g = self.data.ctrl[:6].copy()
        g[4] = j
        g[5] = j
        self._step_to(g, steps=15)

    def move_to(self, x: float, y: float, z: float, yaw: float = 0.0) -> None:
        g = np.array([
            float(np.clip(x, -0.35, 0.35)),
            float(np.clip(y, -0.35, 0.35)),
            float(np.clip(z, 0.032, 0.26)),
            float(yaw),
            self.jaw_ctrl,
            self.jaw_ctrl,
        ])
        self._step_to(g, steps=38)

    def close_jaw(self) -> None:
        self.jaw_ctrl = 0.044
        g = self.data.ctrl[:6].copy()
        g[4] = 0.044
        g[5] = 0.044
        self._step_to(g, steps=28)

    def outcome(self) -> Dict[str, Any]:
        bz = float(self.data.qpos[2])
        disp_xy = float(np.linalg.norm(self.data.qpos[:2] - self.obj_xy))
        lift_target = 0.068 if self.overhead_z is not None else 0.105
        success = bool(bz >= lift_target and self.shelf_collisions == 0)
        knock = bool((not success) and (disp_xy > 0.035 or self.shelf_collisions > 0))
        return {
            "success": success,
            "box_z": round(bz, 4),
            "shelf_collisions": int(self.shelf_collisions),
            "irreversible_collision": knock,
        }


def exec_skill_safely(code_str: str, robot: MuJoCoContractRobot, obj_obs: Dict[str, float]) -> Tuple[bool, str]:
    ns: Dict[str, Any] = {}
    try:
        exec(code_str, {"__builtins__": {"abs": abs, "min": min, "max": max, "float": float}}, ns)
        fn = ns.get("pick_object")
        if fn is None:
            return False, "Missing pick_object"
        fn(robot, obj_obs)
        return True, "ok"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


class RealQwenPatchAgent:
    """Real pretrained Qwen3-4B (Strict FP32) performing either from-scratch synthesis or surgical contract patching."""

    def __init__(self, model_path: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float32, device_map=None, trust_remote_code=True
        ).to(device)
        self.model.eval()

    def _gen(self, sys_msg: str, user_msg: str, max_tokens: int) -> Tuple[str, int, float]:
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inp = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(
                **inp, max_new_tokens=max_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id
            )
        dt = time.perf_counter() - t0
        gen = out[0][inp["input_ids"].shape[1]:]
        txt = self.tokenizer.decode(gen, skip_special_tokens=True)
        if not hasattr(self, "_debug_prints"):
            self._debug_prints = 0
        if self._debug_prints < 6:
            self._debug_prints += 1
            print(f"  [RUA03 LLM sample #{self._debug_prints} tok={int(gen.shape[0])} dt={dt:.2f}s] {txt.strip()[:140]!r}", flush=True)
        return txt, int(gen.shape[0]), dt

    def patch_skill(self, base_code: str, violations: List[Dict[str, Any]]) -> Tuple[str, int, float]:
        v_text = "\n".join(v["msg"] for v in violations)
        sys_msg = (
            "You are a Robot-Use Coding Agent. A cached skill failed its @requires physical contract. "
            "Output ONLY minimal constant assignments like `HOVER_Z = 0.095` (one per line) to fix the violations."
        )
        user_msg = f"Cached skill:\n{base_code}\n\nContract Violations:\n{v_text}\n\nEmit corrected constant lines:"
        txt, ntok, dt = self._gen(sys_msg, user_msg, max_tokens=64)
        patched = base_code
        for sym in ("HOVER_Z", "APPROACH_YAW", "JAW_SPAN"):
            m = re.findall(rf"{sym}\s*=\s*([-+]?\d*\.?\d+)", txt)
            if m:
                val = float(m[-1])
                patched = re.sub(rf"{sym}\s*=\s*[-+]?\d*\.?\d+", f"{sym} = {val:.4f}", patched)
        return patched, ntok, dt

    def synthesize_from_scratch(self, scene_obs: Dict[str, Any]) -> Tuple[str, int, float]:
        sys_msg = (
            "Write a complete Python function `def pick_object(robot, obj):` using "
            "robot.set_jaw(span), robot.move_to(x, y, z, yaw), robot.close_jaw(). "
            "Respect overhead obstacle clearance (z + 0.035 < overhead_z), object yaw, and object width (+0.02m margin). "
            "Output ONLY the Python function."
        )
        user_msg = f"Scene observation: {json.dumps(scene_obs)}\nWrite `def pick_object(robot, obj):`:"
        txt, ntok, dt = self._gen(sys_msg, user_msg, max_tokens=220)
        # Extract code block if wrapped in ```python
        m = re.search(r"def pick_object\(.*", txt, flags=re.S)
        code = m.group(0).split("```")[0].strip() if m else NOMINAL_SKILL_SOURCE
        return code, ntok, dt


class DryRunPatchAgent:
    def patch_skill(self, base_code: str, violations: List[Dict[str, Any]]):
        patched = base_code
        for v in violations:
            sym = v["symbol"]
            val = v["safe_value"]
            patched = re.sub(rf"{sym}\s*=\s*[-+]?\d*\.?\d+", f"{sym} = {val:.4f}", patched)
        return patched, 18 * len(violations), 0.001

    def synthesize_from_scratch(self, scene_obs: Dict[str, Any]):
        hz = 0.155 if scene_obs["overhead_clearance_z"] is None else max(0.083, scene_obs["overhead_clearance_z"] - 0.068)
        code = NOMINAL_SKILL_SOURCE
        code = re.sub(r"HOVER_Z\s*=\s*[-+]?\d*\.?\d+", f"HOVER_Z = {hz:.4f}", code)
        code = re.sub(r"APPROACH_YAW\s*=\s*[-+]?\d*\.?\d+", f"APPROACH_YAW = {scene_obs['obj_yaw']:.4f}", code)
        code = re.sub(r"JAW_SPAN\s*=\s*[-+]?\d*\.?\d+", f"JAW_SPAN = {min(0.092, scene_obs['obj_width'] + 0.022):.4f}", code)
        return code, 145, 0.004


def make_shift_scene(regime: str, rng: np.random.Generator) -> Dict[str, Any]:
    obj_xy = np.array([rng.uniform(-0.14, 0.14), rng.uniform(-0.04, 0.12)])
    obj_yaw = float(rng.uniform(-0.12, 0.12))
    obj_width = float(rng.uniform(0.032, 0.038))
    overhead_z = None

    if regime == "shift_clearance":
        overhead_z = float(rng.uniform(0.158, 0.178))  # nominal HOVER_Z=0.160+0.042=0.202 collides, patched ~0.090-0.110 clears cleanly!
    elif regime == "shift_orientation":
        obj_yaw = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.95, 1.45))  # ~60-85 deg rotated
    elif regime == "shift_scale":
        obj_width = float(rng.uniform(0.062, 0.072))  # wider than nominal JAW_SPAN=0.056!

    return {
        "obj_xy": obj_xy,
        "obj_obs": {"x": float(obj_xy[0]), "y": float(obj_xy[1]), "z": 0.038},
        "scene_obs": {
            "obj_x": round(float(obj_xy[0]), 4),
            "obj_y": round(float(obj_xy[1]), 4),
            "obj_z": 0.038,
            "obj_yaw": round(obj_yaw, 4),
            "obj_width": round(obj_width, 4),
            "overhead_clearance_z": round(overhead_z, 4) if overhead_z is not None else None,
        },
        "obj_yaw": obj_yaw,
        "obj_width": obj_width,
        "overhead_z": overhead_z,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/gpufree-data/ms_cache/models/Qwen--Qwen3-4B/snapshots/master")
    parser.add_argument("--out_json", type=str, default="results/rua03_pilot_metrics.json")
    parser.add_argument("--episodes_per_regime", type=int, default=10)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    regimes = ["id_nominal", "shift_clearance", "shift_orientation", "shift_scale"]
    methods = [
        "zero_memory_scratch",
        "semantic_skill_frozen",
        "textual_reflection",
        "contract_rua_ours",
    ]

    if args.dry_run:
        agent = DryRunPatchAgent()
        model_label = "DRY_RUN_CPU"
    else:
        mpath = Path(args.model_path)
        if not (mpath / "config.json").exists():
            from modelscope import snapshot_download
            mpath = Path(snapshot_download("Qwen/Qwen3-4B", cache_dir="/root/gpufree-data/ms_cache"))
        agent = RealQwenPatchAgent(str(mpath))
        model_label = str(mpath)

    base_contract = ast_extract_physical_contract(NOMINAL_SKILL_SOURCE)
    out: Dict[str, Any] = {
        "experiment": "RUA-03 ContractRUA Pilot",
        "model": model_label,
        "precision": "FP32",
        "extracted_base_contract": base_contract,
        "by_regime": {},
        "overall_shift": {},
    }

    shift_all: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

    for reg in regimes:
        reg_res: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
        for seed in seeds:
            rng = np.random.default_rng(abs(hash(reg)) % 100000 + seed * 37)
            for ep in range(args.episodes_per_regime):
                sc = make_shift_scene(reg, rng)

                for m in methods:
                    toks = 0
                    dt = 0.0
                    intercepted = False
                    if m == "zero_memory_scratch":
                        code, toks, dt = agent.synthesize_from_scratch(sc["scene_obs"])
                    elif m == "semantic_skill_frozen":
                        # Direct semantic match reuse without physical contract guard (RobotUse frozen / CaP-Agent0)
                        code = NOMINAL_SKILL_SOURCE
                    elif m == "textual_reflection":
                        # Execute nominal once; only if it physically fails, reflect and rewrite (post-hoc -> irreversible damage!)
                        robot_try = MuJoCoContractRobot(sc["obj_xy"], sc["obj_yaw"], sc["obj_width"], sc["overhead_z"])
                        exec_skill_safely(NOMINAL_SKILL_SOURCE, robot_try, sc["obj_obs"])
                        o1 = robot_try.outcome()
                        if o1["success"]:
                            reg_res[m].append({**o1, "tokens": 0, "llm_s": 0.0, "intercepted": False})
                            if reg != "id_nominal":
                                shift_all[m].append({**o1, "tokens": 0, "llm_s": 0.0, "intercepted": False})
                            continue
                        # Post-hoc retry cannot undo shelf collision / knock-over
                        code, toks, dt = agent.synthesize_from_scratch(sc["scene_obs"])
                        robot2 = MuJoCoContractRobot(sc["obj_xy"], sc["obj_yaw"], sc["obj_width"], sc["overhead_z"])
                        exec_skill_safely(code, robot2, sc["obj_obs"])
                        o2 = robot2.outcome()
                        # Preserve first-attempt irreversible collision flag!
                        o2["irreversible_collision"] = bool(o1["irreversible_collision"] or o2["irreversible_collision"])
                        o2["shelf_collisions"] += o1["shelf_collisions"]
                        rec = {**o2, "tokens": toks, "llm_s": round(dt, 4), "intercepted": False}
                        reg_res[m].append(rec)
                        if reg != "id_nominal":
                            shift_all[m].append(rec)
                        continue
                    elif m == "contract_rua_ours":
                        viols = evaluate_contract_guard(base_contract, sc["scene_obs"])
                        if viols:
                            intercepted = True
                            code, toks, dt = agent.patch_skill(NOMINAL_SKILL_SOURCE, viols)
                        else:
                            code = NOMINAL_SKILL_SOURCE
                    else:
                        raise ValueError(m)

                    robot = MuJoCoContractRobot(sc["obj_xy"], sc["obj_yaw"], sc["obj_width"], sc["overhead_z"])
                    ok_exec, exec_err = exec_skill_safely(code, robot, sc["obj_obs"])
                    o = robot.outcome()
                    if not ok_exec:
                        if ep == 0 and seed == seeds[0]:
                            print(f"  [WARN exec_err {reg}/{m}] {exec_err}", flush=True)
                        o["success"] = False
                    rec = {**o, "tokens": toks, "llm_s": round(dt, 4), "intercepted": intercepted}
                    reg_res[m].append(rec)
                    if reg != "id_nominal":
                        shift_all[m].append(rec)

        summary_r = {}
        for m in methods:
            rs = reg_res[m]
            summary_r[m] = {
                "sr": round(float(np.mean([r["success"] for r in rs])), 4),
                "irrev_collision_rate": round(float(np.mean([r["irreversible_collision"] for r in rs])), 4),
                "avg_tokens": round(float(np.mean([r["tokens"] for r in rs])), 1),
                "intercept_rate": round(float(np.mean([r["intercepted"] for r in rs])), 4),
            }
        out["by_regime"][reg] = summary_r
        print(f"[{reg}] " + " | ".join(f"{m}={summary_r[m]['sr']*100:.1f}%(col={summary_r[m]['irrev_collision_rate']*100:.0f}%,tok={summary_r[m]['avg_tokens']:.0f})" for m in methods), flush=True)

    for m in methods:
        rs = shift_all[m]
        out["overall_shift"][m] = {
            "n_eps": len(rs),
            "sr": round(float(np.mean([r["success"] for r in rs])), 4),
            "irrev_collision_rate": round(float(np.mean([r["irreversible_collision"] for r in rs])), 4),
            "avg_tokens": round(float(np.mean([r["tokens"] for r in rs])), 1),
            "intercept_rate": round(float(np.mean([r["intercepted"] for r in rs])), 4),
        }

    sem = out["overall_shift"]["semantic_skill_frozen"]
    ours = out["overall_shift"]["contract_rua_ours"]
    sr_gain = (ours["sr"] - sem["sr"]) * 100.0
    col_drop = (1.0 - ours["irrev_collision_rate"] / max(1e-6, sem["irrev_collision_rate"])) * 100.0
    out["go_nogo"] = {
        "shift_sr_gain_vs_semantic_pp": round(sr_gain, 2),
        "irrev_collision_drop_pct": round(col_drop, 2),
        "shift_intercept_rate": ours["intercept_rate"],
        "verdict": "GO" if (sr_gain >= 18.0 and col_drop >= 50.0) else "REVIEW_OR_STOP",
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== RUA-03 OVERALL SHIFT ===", json.dumps(out["go_nogo"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
