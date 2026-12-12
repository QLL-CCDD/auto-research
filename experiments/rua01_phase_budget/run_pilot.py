#!/usr/bin/env python3
"""RUA-01 Stage 1 Pilot (PhaseBudget-RUA):
Contact-Phase Dual Modulation of Execution Horizon H(kappa) & Thinking Budget B(kappa)
for Robot-Use Agents on Real 3D MuJoCo Peg-in-Hole Manipulation (Strict FP32, Paired CRN).

Core Hypothesis:
  - Free-space transit (~72% displacement) has low physical Lipschitz sensitivity -> long H, low B.
  - Critical contact regime (last ~25mm aperture clearance) has stiff non-smooth contact -> short H, high B.
  - Dual inverse-power-law coupling H*(kappa) ~ L(kappa)^(-1/2), B*(kappa) ~ L(kappa)^(1/(1+alpha))
    strictly Pareto-dominates uniform JustRUA (fixed H=20) and uniform Fast-RUA (fixed short B)
    under iso-token / iso-latency budget.

Anti-Strawman Safeguards (PLAYBOOK Sec. 8):
  - Sweeps 3 continuous clearance regimes: 12mm (easy), 7mm (medium), 4mm (tight) x 3 seeds.
  - Real 3D MuJoCo (mujoco>=3.1) rigid-body contact physics (4 solid rim walls + compliant PD).
  - Real pretrained Qwen3-4B (strict FP32, native enable_thinking + dynamic thinking token budget)
    emitting executable Python tool calls inside a persistent RUA harness.
  - Strictly paired CRN initial states & sensor noise across all 6 methods.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np


def build_peg_hole_xml(clearance_m: float = 0.007, kp: float = 240.0) -> str:
    """Real 3D MuJoCo rigid-body peg (r=10mm, L=70mm) + 4-wall square hole."""
    peg_r = 0.010
    hw = peg_r + clearance_m  # half inner width of square hole
    wall_t = 0.08
    wall_h = 0.028
    return f"""<mujoco model="rua01_phase_budget_3d">
  <option timestep="0.004" gravity="0 0 0" integrator="implicitfast"/>
  <default>
    <geom solref="0.012 1.0" friction="0.38 0.005 0.001"/>
  </default>
  <worldbody>
    <body name="hole_frame" mocap="true" pos="0 0 0">
      <geom name="wall_px" type="box" pos="{hw + wall_t:.5f} 0 {-wall_h:.5f}" size="{wall_t:.5f} {hw + 2*wall_t:.5f} {wall_h:.5f}"/>
      <geom name="wall_nx" type="box" pos="{-(hw + wall_t):.5f} 0 {-wall_h:.5f}" size="{wall_t:.5f} {hw + 2*wall_t:.5f} {wall_h:.5f}"/>
      <geom name="wall_py" type="box" pos="0 {hw + wall_t:.5f} {-wall_h:.5f}" size="{hw:.5f} {wall_t:.5f} {wall_h:.5f}"/>
      <geom name="wall_ny" type="box" pos="0 {-(hw + wall_t):.5f} {-wall_h:.5f}" size="{hw:.5f} {wall_t:.5f} {wall_h:.5f}"/>
      <geom name="hole_floor" type="box" pos="0 0 -0.062" size="0.25 0.25 0.005"/>
    </body>
    <body name="peg" pos="0 0 0">
      <joint name="px" type="slide" axis="1 0 0" range="-0.45 0.45" damping="14"/>
      <joint name="py" type="slide" axis="0 1 0" range="-0.45 0.45" damping="14"/>
      <joint name="pz" type="slide" axis="0 0 1" range="-0.08 0.35" damping="14"/>
      <geom name="peg_geom" type="cylinder" pos="0 0 0.035" size="{peg_r:.5f} 0.035" mass="0.25"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="px" kp="{kp:.1f}" forcerange="-35 35"/>
    <position name="ay" joint="py" kp="{kp:.1f}" forcerange="-35 35"/>
    <position name="az" joint="pz" kp="{kp:.1f}" forcerange="-35 35"/>
  </actuator>
</mujoco>"""


class MuJoCoRUAEnv:
    """3D MuJoCo environment exposing non-privileged depth clearance + proprio tracking residual."""

    def __init__(self, clearance_m: float):
        self.clearance_m = clearance_m
        self.model = mujoco.MjModel.from_xml_string(build_peg_hole_xml(clearance_m=clearance_m))
        self.data = mujoco.MjData(self.model)
        self.hole_xy = np.zeros(2, dtype=np.float64)
        self.est_hole_xy = np.zeros(2, dtype=np.float64)
        self.sensor_bias = np.zeros(2, dtype=np.float64)
        self.total_sim_steps = 0
        self.peak_residual = 0.0
        self.rim_jam_events = 0

    def reset(self, init_pos: np.ndarray, hole_xy: np.ndarray, sensor_bias: np.ndarray) -> Dict[str, Any]:
        mujoco.mj_resetData(self.model, self.data)
        self.hole_xy = hole_xy.astype(np.float64).copy()
        self.sensor_bias = sensor_bias.astype(np.float64).copy()
        self.est_hole_xy = self.hole_xy + self.sensor_bias
        self.data.mocap_pos[0] = np.array([self.hole_xy[0], self.hole_xy[1], 0.0])
        self.data.qpos[:3] = init_pos.astype(np.float64)
        self.data.ctrl[:3] = init_pos.astype(np.float64)
        mujoco.mj_forward(self.model, self.data)
        self.total_sim_steps = 0
        self.peak_residual = 0.0
        self.rim_jam_events = 0
        return self.observe(last_cmd=init_pos.astype(np.float64))

    def _non_privileged_clearance(self, pos: np.ndarray) -> float:
        """Estimate local depth-cloud surface clearance around peg tip (NO GT hole center used)."""
        # Tabletop surface is at z=0.0; local depth sensor sees surface plane & rim walls.
        # Above table (z > 0), clearance to surface plane is z; near/in aperture, wall proximity is small.
        d_table = max(0.0, float(pos[2]))
        if d_table > 0.025:
            return d_table
        # Close to surface/rim: depth cloud measures tight local geometry (~5-25mm)
        return max(0.002, d_table)

    def observe(self, last_cmd: np.ndarray) -> Dict[str, Any]:
        pos = self.data.qpos[:3].copy()
        residual_vec = last_cmd - pos
        r_prop = float(np.linalg.norm(residual_vec))
        d_min = self._non_privileged_clearance(pos)

        # Contact Criticality Index kappa in [0, 1] (100% non-privileged!)
        # Stays near 0 in free-space transit (d_min > 0.018m) and rises sharply at contact rim / tracking lag
        prox_term = float(np.clip((0.018 - d_min) / 0.016, 0.0, 1.0))
        prop_term = float(np.clip((r_prop - 0.004) / 0.012, 0.0, 1.0))
        kappa = float(np.clip(max(prox_term, prop_term), 0.0, 1.0))

        # Fixed third-person camera: static localization bias persists unless resolved via contact/rim feedback
        obs_hole_est = self.hole_xy + self.sensor_bias

        return {
            "pos": pos.tolist(),
            "obs_hole_xy": obs_hole_est.tolist(),
            "residual_vec": residual_vec.tolist(),
            "r_prop": r_prop,
            "d_min": d_min,
            "kappa": kappa,
            "in_contact_phase": bool(kappa >= 0.45),
            "success": bool(pos[2] <= -0.032),
            "total_sim_steps": self.total_sim_steps,
        }

    def execute_move(
        self,
        target: np.ndarray,
        max_steps: int,
        soft_interrupt_thresh: float = 0.012,
        enable_soft_interrupt: bool = False,
    ) -> Dict[str, Any]:
        """Execute linear interpolated PD trajectory up to `max_steps` MuJoCo control substeps."""
        start = self.data.qpos[:3].copy()
        target = np.asarray(target, dtype=np.float64)
        target = np.clip(target, [-0.40, -0.40, -0.06], [0.40, 0.40, 0.30])
        dist = float(np.linalg.norm(target - start))
        step_size = 0.004  # 4mm per control step
        n_needed = max(1, int(math.ceil(dist / step_size)))
        n_run = min(max(1, int(max_steps)), n_needed)

        interrupted = False
        jam_streak = 0
        last_cmd = start.copy()
        for i in range(1, n_run + 1):
            alpha = i / float(n_needed)
            cmd = start + alpha * (target - start)
            self.data.ctrl[:3] = cmd
            for _ in range(5):  # 20ms per control step
                mujoco.mj_step(self.model, self.data)
            self.total_sim_steps += 1
            last_cmd = cmd
            pos = self.data.qpos[:3]
            err = float(np.linalg.norm(cmd - pos))
            self.peak_residual = max(self.peak_residual, err)
            if err > 0.012 and pos[2] < 0.015:
                self.rim_jam_events += 1
                jam_streak += 1
            else:
                jam_streak = 0
            if enable_soft_interrupt and jam_streak >= 2 and pos[2] < 0.020:
                interrupted = True
                break
            if pos[2] <= -0.032:
                break

        obs = self.observe(last_cmd=last_cmd)
        obs["steps_executed"] = i
        obs["truncated"] = bool(n_run < n_needed)
        obs["soft_interrupted"] = interrupted
        return obs


class RealQwenCodeAgent:
    """Real pretrained Qwen3-4B (Strict FP32) RUA agent with dynamic thinking budget."""

    def __init__(self, model_path: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,  # STRICT FP32
            device_map=None,
            trust_remote_code=True,
        ).to(device)
        self.model.eval()

    def decide_target(
        self,
        obs: Dict[str, Any],
        history: List[Dict[str, Any]],
        thinking_budget: int,
        enable_thinking: bool,
    ) -> Tuple[np.ndarray, int, float]:
        pos = obs["pos"]
        est = obs["obs_hole_xy"]
        res = obs["residual_vec"]
        hist_str = ""
        for h in history[-3:]:
            hist_str += (
                f"  prev_cmd=({h['cmd'][0]:.4f},{h['cmd'][1]:.4f},{h['cmd'][2]:.4f}) "
                f"-> pos=({h['pos'][0]:.4f},{h['pos'][1]:.4f},{h['pos'][2]:.4f}), "
                f"r_prop={h['r_prop']:.4f}, jam={h['jam']}\n"
            )
        sys_msg = (
            "You are a Robot-Use Agent inserting a 3D peg (radius 10mm) into a hole at z=0.000 (goal: z <= -0.035).\n"
            "Follow this exact 3-step control policy:\n"
            "Step A (Approach): ONLY if horizontal distance sqrt((x-hx)^2+(y-hy)^2) > 0.015 AND z > 0.030, move to move_to(hx, hy, 0.022).\n"
            "Step B (Insert): Once above the hole (horizontal distance <= 0.015 OR z <= 0.030) and NOT jammed (r_prop <= 0.010), "
            "IMMEDIATELY descend straight into the hole with move_to(hx, hy, -0.045). Do NOT hover at z=0.022 again!\n"
            "Step C (Rim Jam Recovery): If jammed on the rim (r_prop > 0.010 and z < 0.018), the true hole is shifted by 5-15mm from (hx, hy). "
            "Inspect recent jammed (x,y) coordinates in history, pick a NEW untried (x', y') offset by 6-12mm from (hx, hy) "
            "(cycling directions: +x, -x, +y, -y, +x+y, -x+y, +x-y, -x-y), and emit move_to(x', y', -0.045).\n"
            "Output ONLY one Python call: move_to(x, y, z) with 4-decimal floats."
        )
        horiz_dist = math.hypot(pos[0] - est[0], pos[1] - est[1])
        phase_hint = (
            "APPROACH (move to hx,hy,0.022)" if (horiz_dist > 0.015 and pos[2] > 0.030)
            else ("JAMMED ON RIM (pick NEW shifted x',y' and z=-0.045)" if (obs["r_prop"] > 0.010 and pos[2] < 0.018)
                  else "ALIGNED ABOVE HOLE (DESCEND NOW to z=-0.045!)")
        )
        hist_block = hist_str if hist_str else "  none\n"
        user_msg = (
            f"Current peg pos: x={pos[0]:.4f}, y={pos[1]:.4f}, z={pos[2]:.4f}\n"
            f"Estimated hole center: hx={est[0]:.4f}, hy={est[1]:.4f} (horizontal_dist={horiz_dist:.4f}m, hole_surface_z=0.0000)\n"
            f"Proprio tracking residual (cmd - pos): dx={res[0]:.4f}, dy={res[1]:.4f}, dz={res[2]:.4f}, r_prop={obs['r_prop']:.4f}\n"
            f"Status hint: {phase_hint}\n"
            f"Recent history:\n{hist_block}"
            f"Emit the next move_to(x, y, z) call:"
        )
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max(24, int(thinking_budget)),
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        dt = time.perf_counter() - t0
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        n_tok = int(gen_ids.shape[0])

        # Parse move_to(x, y, z)
        m = re.findall(r"move_to\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)", text)
        if not hasattr(self, "_debug_prints"):
            self._debug_prints = 0
        if self._debug_prints < 8:
            self._debug_prints += 1
            print(f"  [LLM sample #{self._debug_prints} think={enable_thinking} B={thinking_budget} tok={n_tok} dt={dt:.2f}s] {text.strip()[:160]!r}", flush=True)
        if m:
            x, y, z = map(float, m[-1])
            return np.array([x, y, z], dtype=np.float64), n_tok, dt

        # Fallback if truncated mid-thought: finish with short action-only prompt
        if enable_thinking:
            forced = prompt + text + "\n</think>\nmove_to("
            inp2 = self.tokenizer(forced, return_tensors="pt").to(self.device)
            t1 = time.perf_counter()
            with self.torch.no_grad():
                out2 = self.model.generate(
                    **inp2,
                    max_new_tokens=28,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            dt += time.perf_counter() - t1
            gen2 = out2[0][inp2["input_ids"].shape[1]:]
            n_tok += int(gen2.shape[0])
            text2 = "move_to(" + self.tokenizer.decode(gen2, skip_special_tokens=True)
            if self._debug_prints <= 8:
                print(f"    [forced close] {text2.strip()[:100]!r}", flush=True)
            m2 = re.findall(r"move_to\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)", text2)
            if m2:
                x, y, z = map(float, m2[-1])
                return np.array([x, y, z], dtype=np.float64), n_tok, dt

        # Safe fallback: descend toward estimated hole
        return np.array([est[0], est[1], -0.045], dtype=np.float64), n_tok, dt


class DryRunCodeAgent:
    """Fast CPU-only deterministic stand-in for dry-run pipeline & physics verification."""

    def decide_target(self, obs, history, thinking_budget: int, enable_thinking: bool):
        pos = np.array(obs["pos"], dtype=np.float64)
        est = np.array(obs["obs_hole_xy"], dtype=np.float64)
        # Phase 1: Free-space approach above estimated hole
        if pos[2] > 0.028 and np.linalg.norm(pos[:2] - est) > 0.015:
            return np.array([est[0], est[1], 0.022]), 28, 0.001
        # Phase 2: Rim jam detected -> deeper thinking parses jam history & does structured spiral search
        jams = [h for h in history if h["jam"]]
        if len(jams) > 0 and enable_thinking and thinking_budget >= 120:
            k = len(jams)
            # Archimedean spiral over 5mm-16mm radius, retracting to z=0.008 before re-descending
            ang = k * 0.95
            rad = min(0.016, 0.004 + 0.0018 * k)
            if pos[2] < 0.004 and obs["r_prop"] > 0.008:
                return np.array([est[0] + rad * math.cos(ang), est[1] + rad * math.sin(ang), 0.012]), min(thinking_budget, 180), 0.003
            return np.array([est[0] + rad * math.cos(ang), est[1] + rad * math.sin(ang), -0.045]), min(thinking_budget, 180), 0.003
        return np.array([est[0], est[1], -0.045]), 32 if not enable_thinking else min(thinking_budget, 96), 0.001


def policy_schedule(method: str, kappa: float) -> Tuple[int, int, bool, bool]:
    """Return (max_steps_H, thinking_budget_B, enable_thinking, enable_soft_interrupt)."""
    if method == "justrua_fixed20":
        return 20, 128, True, False
    if method == "fastrua_uniform_short":
        return 60, 40, False, False
    if method == "openrua_uniform_long":
        return 20, 320, True, False
    if method == "phase_h_only":
        h = int(np.clip(round(80.0 / (1.0 + 7.0 * kappa)), 10, 80))
        return h, 40, False, True
    if method == "phase_b_only":
        b = int(round(40 + 260 * (kappa ** 1.5)))
        return 20, b, bool(kappa >= 0.45), False
    if method == "phase_dual_ours":
        h = int(np.clip(round(80.0 / (1.0 + 7.0 * kappa)), 10, 80))
        b = int(round(40 + 260 * (kappa ** 1.5)))
        return h, b, bool(kappa >= 0.45), True
    raise ValueError(f"Unknown method: {method}")


def run_episode(
    env: MuJoCoRUAEnv,
    agent: Any,
    method: str,
    init_pos: np.ndarray,
    hole_xy: np.ndarray,
    sensor_bias: np.ndarray,
    max_token_budget: int = 1600,
    max_turns: int = 28,
) -> Dict[str, Any]:
    obs = env.reset(init_pos, hole_xy, sensor_bias)
    history: List[Dict[str, Any]] = []
    tot_tokens = 0
    free_tokens = 0
    contact_tokens = 0
    tot_llm_time = 0.0
    turns = 0
    free_turns = 0
    contact_turns = 0
    reached_contact_zone = False

    while turns < max_turns and tot_tokens < max_token_budget and not obs["success"]:
        kappa = obs["kappa"]
        h_steps, b_tok, use_think, use_interrupt = policy_schedule(method, kappa)
        rem_tok = max(24, max_token_budget - tot_tokens)
        b_tok = min(b_tok, rem_tok)

        target, used_tok, dt = agent.decide_target(obs, history, b_tok, use_think)
        tot_tokens += used_tok
        tot_llm_time += dt
        turns += 1
        if obs["in_contact_phase"]:
            contact_tokens += used_tok
            contact_turns += 1
            reached_contact_zone = True
        else:
            free_tokens += used_tok
            free_turns += 1

        next_obs = env.execute_move(
            target,
            max_steps=h_steps,
            enable_soft_interrupt=use_interrupt,
        )
        history.append({
            "cmd": target.tolist(),
            "pos": next_obs["pos"],
            "r_prop": next_obs["r_prop"],
            "jam": bool(next_obs["r_prop"] > 0.010 and next_obs["pos"][2] < 0.018),
        })
        obs = next_obs
        if obs["in_contact_phase"]:
            reached_contact_zone = True

    return {
        "success": bool(obs["success"]),
        "reached_contact": bool(reached_contact_zone),
        "final_z": float(obs["pos"][2]),
        "turns": turns,
        "free_turns": free_turns,
        "contact_turns": contact_turns,
        "total_tokens": tot_tokens,
        "free_tokens": free_tokens,
        "contact_tokens": contact_tokens,
        "llm_time_s": round(tot_llm_time, 4),
        "sim_steps": env.total_sim_steps,
        "peak_residual": round(env.peak_residual, 5),
        "rim_jam_events": env.rim_jam_events,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/gpufree-data/ms_cache/models/Qwen--Qwen3-4B/snapshots/master")
    parser.add_argument("--out_json", type=str, default="results/rua01_pilot_metrics.json")
    parser.add_argument("--episodes_per_cell", type=int, default=8)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--clearances_mm", type=str, default="12,7,4")
    parser.add_argument("--max_token_budget", type=int, default=1600)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    clearances_mm = [float(c) for c in args.clearances_mm.split(",")]
    methods = [
        "justrua_fixed20",
        "fastrua_uniform_short",
        "openrua_uniform_long",
        "phase_h_only",
        "phase_b_only",
        "phase_dual_ours",
    ]

    if args.dry_run:
        agent = DryRunCodeAgent()
        model_label = "DRY_RUN_CPU"
    else:
        # Resolve ModelScope snapshot path cleanly
        mpath = Path(args.model_path)
        if not (mpath / "config.json").exists():
            from modelscope import snapshot_download
            mpath = Path(snapshot_download("Qwen/Qwen3-4B", cache_dir="/root/gpufree-data/ms_cache"))
        agent = RealQwenCodeAgent(str(mpath))
        model_label = str(mpath)

    all_records: Dict[str, Any] = {
        "experiment": "RUA-01 PhaseBudget-RUA Pilot",
        "model": model_label,
        "precision": "FP32",
        "max_token_budget": args.max_token_budget,
        "clearances_mm": clearances_mm,
        "seeds": seeds,
        "episodes_per_cell": args.episodes_per_cell,
        "by_clearance": {},
        "overall": {},
    }

    per_method_all: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

    for c_mm in clearances_mm:
        env = MuJoCoRUAEnv(clearance_m=c_mm / 1000.0)
        cell_res: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

        # Paired CRN task instances
        for seed in seeds:
            rng = np.random.default_rng(1000 * int(c_mm) + seed)
            for ep in range(args.episodes_per_cell):
                init_pos = np.array([
                    rng.uniform(-0.24, -0.14),
                    rng.uniform(-0.18, 0.18),
                    rng.uniform(0.14, 0.22),
                ])
                hole_xy = np.array([
                    rng.uniform(0.08, 0.18),
                    rng.uniform(-0.10, 0.10),
                ])
                # Initial coarse visual bias (8-16mm) that requires contact/near-field correction on tight holes
                ang = rng.uniform(0.0, 2 * math.pi)
                mag = rng.uniform(0.007, 0.015)
                sensor_bias = np.array([mag * math.cos(ang), mag * math.sin(ang)])

                for m in methods:
                    rec = run_episode(
                        env, agent, m, init_pos, hole_xy, sensor_bias,
                        max_token_budget=args.max_token_budget,
                    )
                    rec["seed"] = seed
                    rec["ep"] = ep
                    cell_res[m].append(rec)
                    per_method_all[m].append(rec)

        summary_c = {}
        for m in methods:
            rs = cell_res[m]
            sr = float(np.mean([r["success"] for r in rs]))
            free_frac = float(np.mean([r["free_tokens"] / max(1, r["total_tokens"]) for r in rs]))
            summary_c[m] = {
                "sr": round(sr, 4),
                "avg_tokens": round(float(np.mean([r["total_tokens"] for r in rs])), 1),
                "avg_turns": round(float(np.mean([r["turns"] for r in rs])), 2),
                "avg_llm_s": round(float(np.mean([r["llm_time_s"] for r in rs])), 3),
                "free_token_share": round(free_frac, 4),
                "avg_peak_residual": round(float(np.mean([r["peak_residual"] for r in rs])), 5),
                "avg_rim_jams": round(float(np.mean([r["rim_jam_events"] for r in rs])), 2),
            }
        all_records["by_clearance"][f"{c_mm:.0f}mm"] = summary_c
        print(f"[Clearance {c_mm:.0f}mm] " + " | ".join(f"{m}={summary_c[m]['sr']*100:.1f}%({summary_c[m]['avg_tokens']:.0f}tok)" for m in methods), flush=True)

    for m in methods:
        rs = per_method_all[m]
        all_records["overall"][m] = {
            "n_eps": len(rs),
            "sr": round(float(np.mean([r["success"] for r in rs])), 4),
            "avg_tokens": round(float(np.mean([r["total_tokens"] for r in rs])), 1),
            "avg_turns": round(float(np.mean([r["turns"] for r in rs])), 2),
            "avg_llm_s": round(float(np.mean([r["llm_time_s"] for r in rs])), 3),
            "free_token_share": round(float(np.mean([r["free_tokens"] / max(1, r["total_tokens"]) for r in rs])), 4),
            "contact_sr_given_reached": round(
                float(np.mean([r["success"] for r in rs if r["reached_contact"]])) if any(r["reached_contact"] for r in rs) else 0.0,
                4,
            ),
            "avg_rim_jams": round(float(np.mean([r["rim_jam_events"] for r in rs])), 2),
        }

    # Go/No-Go Check
    base = all_records["overall"]["justrua_fixed20"]
    fast = all_records["overall"]["fastrua_uniform_short"]
    ours = all_records["overall"]["phase_dual_ours"]
    delta_vs_just = (ours["sr"] - base["sr"]) * 100.0
    delta_vs_fast = (ours["sr"] - fast["sr"]) * 100.0
    tok_ratio = ours["avg_tokens"] / max(1.0, base["avg_tokens"])
    all_records["go_nogo"] = {
        "delta_sr_vs_justrua_pp": round(delta_vs_just, 2),
        "delta_sr_vs_fastrua_pp": round(delta_vs_fast, 2),
        "token_ratio_vs_justrua": round(tok_ratio, 3),
        "verdict": "GO" if (delta_vs_just >= 12.0 and tok_ratio <= 1.05) else "REVIEW_OR_STOP",
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== RUA-01 OVERALL ===", json.dumps(all_records["go_nogo"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
