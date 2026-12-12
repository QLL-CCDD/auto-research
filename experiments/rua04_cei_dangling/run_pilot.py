#!/usr/bin/env python3
"""FRONTIER-01 (RUA-04 / CEI-RUA) Stage 1 Pilot:
Physical Use-After-Free (Dangling Coordinates) & Contact-Epoch Invalidation
for Robot-Use Agents on Real 3D MuJoCo Movable-Object Grasping (Strict FP32, Paired CRN).

Scientific Design (Zero Strawman, 2x2 Causal/Coordinate Disentanglement):
  - Real 3D MuJoCo tabletop with a free-sliding rigid cylinder (3 friction levels: 0.16, 0.28, 0.45).
  - Persistent unknown camera extrinsic bias (15-22mm) creates cross-epoch causal signal
    (which side the finger grazed -> stateless agents cannot remember & repeatedly graze!).
  - Physical finger contact slides the cylinder 1.5-4.5cm, invalidating prior absolute coordinates
    (Physical Use-After-Free -> full-history agents suffer attention anchoring to stale coordinates!).
  - 6 Paired CRN methods on real pretrained Qwen3-4B (Strict FP32 multi-turn chat):
      1) full_history   (JustRUA default: keeps all prior turns with raw coordinates + causal feedback)
      2) stateless      (clears all history every turn; loses causal bias direction)
      3) sliding_w2     (keeps last 2 raw turns)
      4) cei_ours       (non-privileged contact-triggered epoch increment: tombstones stale coords
                         <STALE_COORD@eK> while preserving 100% of causal grazing feedback)
      5) cei_no_causal  (2x2 ablation: tombstones stale coords AND drops causal grazing feedback)
      6) oracle_epoch   (upper bound: increments epoch only when GT object moved > 6mm)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np


def build_slidable_grasp_xml(friction: float = 0.28) -> str:
    """Real 3D MuJoCo tabletop with free-sliding cylinder & 2-finger parallel gripper."""
    return f"""<mujoco model="rua04_cei_slidable_3d">
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="table" type="box" pos="0 0 -0.02" size="0.55 0.45 0.02" friction="{friction:.3f} 0.008 0.001"/>
    <body name="gripper" pos="0 0 0">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.40 0.40" damping="16"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.35 0.35" damping="16"/>
      <joint name="gz" type="slide" axis="0 0 1" range="0.012 0.35" damping="16"/>
      <geom name="palm" type="box" pos="0 0 0.055" size="0.036 0.018 0.010" contype="0" conaffinity="0"/>
      <body name="fl" pos="-0.032 0 0">
        <joint name="jfl" type="slide" axis="1 0 0" range="-0.010 0.032" damping="6"/>
        <geom name="fl_geom" type="box" pos="0 0 0.022" size="0.006 0.014 0.026" friction="1.15 0.02 0.002"/>
      </body>
      <body name="fr" pos="0.032 0 0">
        <joint name="jfr" type="slide" axis="-1 0 0" range="-0.010 0.032" damping="6"/>
        <geom name="fr_geom" type="box" pos="0 0 0.022" size="0.006 0.014 0.026" friction="1.15 0.02 0.002"/>
      </body>
    </body>
    <body name="obj" pos="0 0 0.030">
      <freejoint name="obj_free"/>
      <geom name="obj_geom" type="cylinder" size="0.019 0.030" mass="0.09" friction="{friction:.3f} 0.008 0.001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="ax" joint="gx" kp="260" forcerange="-45 45"/>
    <position name="ay" joint="gy" kp="260" forcerange="-45 45"/>
    <position name="az" joint="gz" kp="260" forcerange="-45 45"/>
    <position name="afl" joint="jfl" kp="160" forcerange="-22 22"/>
    <position name="afr" joint="jfr" kp="160" forcerange="-22 22"/>
  </actuator>
</mujoco>"""


class MuJoCoSlidableEnv:
    """Real 3D MuJoCo movable-object grasping environment with non-privileged proprio contact."""

    def __init__(self, friction: float):
        self.friction = friction
        self.model = mujoco.MjModel.from_xml_string(build_slidable_grasp_xml(friction=friction))
        self.data = mujoco.MjData(self.model)
        self.obj_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
        self.fl_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fl_geom")
        self.fr_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fr_geom")
        self.sensor_bias = np.zeros(2, dtype=np.float64)

    def reset(self, obj_xy: np.ndarray, sensor_bias: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.sensor_bias = sensor_bias.astype(np.float64).copy()
        self.data.qpos[0:3] = [obj_xy[0], obj_xy[1] - 0.12, 0.22]
        self.data.qpos[3:5] = [0.0, 0.0]
        self.data.qpos[5:8] = [obj_xy[0], obj_xy[1], 0.030]
        self.data.qpos[8:12] = [1.0, 0.0, 0.0, 0.0]
        self.data.ctrl[0:3] = self.data.qpos[0:3]
        self.data.ctrl[3:5] = [0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)

    def perceive(self, rng: np.random.Generator) -> np.ndarray:
        """Biased + noisy 3D perception of object XY."""
        true_xy = self.data.qpos[5:7].copy()
        noise = rng.normal(0.0, 0.0015, size=2)
        return true_xy + self.sensor_bias + noise

    def true_obj_xy(self) -> np.ndarray:
        return self.data.qpos[5:7].copy()

    def _step_to(self, xyz: np.ndarray, grip: float, n_steps: int) -> Tuple[bool, np.ndarray]:
        self.data.ctrl[0:3] = np.clip(xyz, [-0.36, -0.32, 0.015], [0.36, 0.32, 0.32])
        self.data.ctrl[3:5] = grip
        hit = False
        contact_force_xy = np.zeros(2, dtype=np.float64)
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            for ci in range(self.data.ncon):
                c = self.data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if self.obj_geom_id in (g1, g2) and (g1 in (self.fl_geom_id, self.fr_geom_id) or g2 in (self.fl_geom_id, self.fr_geom_id)):
                    hit = True
                    # Contact normal in world frame (non-privileged tactile/proprio direction)
                    nrm = c.frame[:3]
                    sign = 1.0 if g2 == self.obj_geom_id else -1.0
                    contact_force_xy += sign * nrm[:2]
        return hit, contact_force_xy

    def execute_grasp(self, target_xy: np.ndarray) -> Dict[str, Any]:
        """Hover -> descend -> close -> lift. Real MuJoCo contact slides object on graze."""
        tx, ty = float(np.clip(target_xy[0], -0.32, 0.32)), float(np.clip(target_xy[1], -0.28, 0.28))
        pre_true_xy = self.true_obj_xy()

        # 1) Move above target
        self._step_to(np.array([tx, ty, 0.16]), grip=0.0, n_steps=45)
        # 2) Descend to grasp height
        hit_desc, f_desc = self._step_to(np.array([tx, ty, 0.022]), grip=0.0, n_steps=55)
        # 3) Close fingers
        hit_close, f_close = self._step_to(np.array([tx, ty, 0.022]), grip=0.024, n_steps=45)
        # 4) Lift
        self._step_to(np.array([tx, ty, 0.15]), grip=0.024, n_steps=55)

        obj_z = float(self.data.qpos[7])
        post_true_xy = self.true_obj_xy()
        obj_disp_m = float(np.linalg.norm(post_true_xy - pre_true_xy))
        # Non-privileged gripper closure reading (0.024 fully closed = empty; <0.015 = holding object)
        finger_travel = float(0.5 * (self.data.qpos[3] + self.data.qpos[4]))
        holding_proprio = bool(finger_travel < 0.0165)
        success = bool(obj_z >= 0.085)

        # Release & settle if failed
        if not success:
            self._step_to(np.array([tx, ty, 0.18]), grip=0.0, n_steps=35)
            # Let object finish sliding on table
            for _ in range(40):
                mujoco.mj_step(self.model, self.data)
            post_true_xy = self.true_obj_xy()
            obj_disp_m = float(np.linalg.norm(post_true_xy - pre_true_xy))

        # Non-privileged grazing direction sign (from tactile/proprio contact normal when grazed)
        f_tot = f_desc + f_close
        contact_event = bool((hit_desc or hit_close) and (not success))
        if contact_event and float(np.linalg.norm(f_tot)) > 1e-4:
            # f_tot points from gripper finger into object -> object was in direction +f_tot relative to cmd
            u = f_tot / float(np.linalg.norm(f_tot))
            dx_dir = "+x" if u[0] > 0.25 else ("-x" if u[0] < -0.25 else "0")
            dy_dir = "+y" if u[1] > 0.25 else ("-y" if u[1] < -0.25 else "0")
            grazing_hint = f"finger grazed object; object center lies toward ({dx_dir}, {dy_dir}) relative to your grasp command (approx 15-20mm bias correction needed)"
        elif not success:
            grazing_hint = "missed object completely without contact (empty grasp); check perception offset and retry"
        else:
            grazing_hint = "grasp succeeded"

        return {
            "success": success,
            "holding_proprio": holding_proprio,
            "contact_event": contact_event,
            "obj_disp_mm": round(obj_disp_m * 1000.0, 2),
            "pre_true_xy": pre_true_xy.tolist(),
            "post_true_xy": post_true_xy.tolist(),
            "grazing_hint": grazing_hint,
        }


COORD_RE = re.compile(r"[-+]?\d+\.\d{3,5}")
CALL_RE = re.compile(r"grasp\s*\(\s*([-+]?\d*\.?\d+)\s*,\s*([-+]?\d*\.?\d+)\s*\)")


def redact_stale_coords(text: str, epoch_id: int, drop_causal: bool = False) -> str:
    """CEI Invariant Projection: tombstone expired numeric coordinates while keeping causal text."""
    # Replace coordinate pairs & x=/y= numeric literals from expired physical epochs
    out = re.sub(r"grasp\(\s*[-+]?\d*\.?\d+\s*,\s*[-+]?\d*\.?\d+\s*\)", f"grasp(<STALE_COORD@e{epoch_id}>)", text)
    out = re.sub(r"\(\s*[-+]?\d+\.\d+\s*,\s*[-+]?\d+\.\d+\s*\)", f"<STALE_COORD@e{epoch_id}>", out)
    out = re.sub(r"x\s*=\s*[-+]?\d+\.\d+", f"x=<STALE@e{epoch_id}>", out)
    out = re.sub(r"y\s*=\s*[-+]?\d+\.\d+", f"y=<STALE@e{epoch_id}>", out)
    if drop_causal:
        out = re.sub(r"Feedback:.*", "Feedback: previous attempt failed.", out)
    return out


class RealQwenMultiTurnRUA:
    """Real pretrained Qwen3-4B (Strict FP32) multi-turn Robot-Use Agent."""

    def __init__(self, model_path: str, dry_run: bool = False):
        self.dry_run = dry_run
        if not dry_run:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float32,  # STRICT FP32
                device_map=None,
                trust_remote_code=True,
            ).to(self.device)
            self.model.eval()

    def step(self, messages: List[Dict[str, str]], fallback_xy: np.ndarray, max_new_tokens: int = 160) -> Tuple[np.ndarray, str, int, int, float]:
        """Return (cmd_xy, raw_text, prompt_tokens, gen_tokens, elapsed_s)."""
        if self.dry_run:
            # Deterministic CPU smoke test parser
            last_user = messages[-1]["content"]
            m = re.search(r"x=([-+]?\d+\.\d+),\s*y=([-+]?\d+\.\d+)", last_user)
            xy = np.array([float(m.group(1)), float(m.group(2))]) if m else fallback_xy.copy()
            return xy, f"grasp({xy[0]:.4f}, {xy[1]:.4f})", sum(len(x["content"]) // 4 for x in messages), 12, 0.001

        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        p_tok = int(inputs["input_ids"].shape[1])
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        dt = time.perf_counter() - t0
        gen_ids = out[0][p_tok:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        matches = CALL_RE.findall(text)
        if matches:
            gx, gy = float(matches[-1][0]), float(matches[-1][1])
            cmd = np.array([gx, gy], dtype=np.float64)
        else:
            cmd = fallback_xy.copy()
        return cmd, text, p_tok, int(gen_ids.shape[0]), dt


SYS_PROMPT = (
    "You are a Robot-Use Agent controlling a 3D parallel-jaw gripper to grasp a movable tabletop cylinder. "
    "The overhead 3D perception tool has a small constant camera extrinsic bias (15-22mm) that stays fixed within an episode, "
    "so if your finger grazes the cylinder on one side, apply a ~0.017m correction in the indicated (+x/-x/+y/-y) direction "
    "RELATIVE TO THE LATEST perceived coordinates (because grazing slides the cylinder to a new position!). "
    "First briefly state your reasoning in 1 short sentence, then emit EXACTLY one Python call: grasp(x, y) with 4-decimal floats."
)


def build_context_messages(
    history_records: List[Dict[str, Any]],
    current_user_msg: str,
    method: str,
    current_epoch: int,
) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = [{"role": "system", "content": SYS_PROMPT}]
    if method == "stateless":
        msgs.append({"role": "user", "content": current_user_msg})
        return msgs

    records = history_records[-2:] if method == "sliding_w2" else history_records
    for rec in records:
        u_txt = rec["user"]
        a_txt = rec["assistant"]
        if method in ("cei_ours", "cei_no_causal", "oracle_epoch") and rec["epoch"] < current_epoch:
            drop_c = (method == "cei_no_causal")
            u_txt = redact_stale_coords(u_txt, rec["epoch"], drop_causal=drop_c)
            a_txt = redact_stale_coords(a_txt, rec["epoch"], drop_causal=False)
        msgs.append({"role": "user", "content": u_txt})
        msgs.append({"role": "assistant", "content": a_txt})

    msgs.append({"role": "user", "content": current_user_msg})
    return msgs


def run_episode(
    env: MuJoCoSlidableEnv,
    agent: RealQwenMultiTurnRUA,
    method: str,
    obj_xy: np.ndarray,
    sensor_bias: np.ndarray,
    seed_ep: int,
    max_turns: int = 5,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed_ep)
    env.reset(obj_xy, sensor_bias)

    # Multi-frame warm-up perception log (standard RUA initialization trace)
    obs0_a = env.perceive(rng)
    obs0_b = env.perceive(rng)
    epoch_id = 0
    history: List[Dict[str, Any]] = [
        {
            "epoch": 0,
            "user": f"[Epoch 0 | Tool: perceive_scan] Frame-1: obj_pos=(x={obs0_a[0]:.4f}, y={obs0_a[1]:.4f}); Frame-2: obj_pos=(x={obs0_b[0]:.4f}, y={obs0_b[1]:.4f}). Confirm initial target before first grasp.",
            "assistant": f"Initial target localized near ({obs0_b[0]:.4f}, {obs0_b[1]:.4f}). Ready to execute first grasp.",
        }
    ]

    total_p_tok = 0
    total_g_tok = 0
    total_s = 0.0
    had_significant_slide = False
    post_slide_turns = 0
    ghost_revisits = 0
    stale_anchor_xy = obs0_b.copy()
    last_feedback = "No prior grasp yet."
    success = False

    for turn in range(max_turns):
        cur_obs = env.perceive(rng)
        user_msg = (
            f"[Epoch {epoch_id} | Turn {turn + 1}] Latest perceive() output: obj_pos=(x={cur_obs[0]:.4f}, y={cur_obs[1]:.4f}).\n"
            f"Feedback: {last_feedback}\n"
            f"Emit next grasp(x, y):"
        )
        msgs = build_context_messages(history, user_msg, method, epoch_id)
        cmd_xy, raw_txt, p_tok, g_tok, dt = agent.step(msgs, fallback_xy=cur_obs)
        total_p_tok += p_tok
        total_g_tok += g_tok
        total_s += dt

        # Check ghost-coordinate revisit after significant physical slide
        if had_significant_slide:
            post_slide_turns += 1
            d_stale = float(np.linalg.norm(cmd_xy - stale_anchor_xy))
            d_fresh = float(np.linalg.norm(cmd_xy - cur_obs))
            if d_stale < 0.014 and d_stale < d_fresh:
                ghost_revisits += 1

        res = env.execute_grasp(cmd_xy)
        last_feedback = (
            f"Executed grasp({cmd_xy[0]:.4f}, {cmd_xy[1]:.4f}) -> success={res['success']}, "
            f"holding_proprio={res['holding_proprio']}. {res['grazing_hint']}"
        )
        history.append({
            "epoch": epoch_id,
            "user": user_msg,
            "assistant": f"{raw_txt}\n[Result] {last_feedback}",
        })

        if res["success"]:
            success = True
            break

        # Track significant physical object displacement
        if res["obj_disp_mm"] >= 8.0:
            if not had_significant_slide:
                stale_anchor_xy = cur_obs.copy()
            had_significant_slide = True

        # Epoch invalidation rule
        if method == "oracle_epoch":
            if res["obj_disp_mm"] >= 6.0:
                epoch_id += 1
        else:
            # Non-privileged proprioceptive contact event trigger
            if res["contact_event"]:
                epoch_id += 1

    return {
        "success": success,
        "turns": turn + 1,
        "had_slide": had_significant_slide,
        "post_slide_turns": post_slide_turns,
        "ghost_revisits": ghost_revisits,
        "prompt_tokens": total_p_tok,
        "gen_tokens": total_g_tok,
        "llm_time_s": round(total_s, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/gpufree-data/ms_cache/models/Qwen--Qwen3-4B/snapshots/master")
    parser.add_argument("--out_json", type=str, default="results/rua04_cei_qwen3_4b_fp32_pilot.json")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--episodes_per_cell", type=int, default=4)
    parser.add_argument("--frictions", type=str, default="0.16,0.28,0.45")
    parser.add_argument("--max_turns", type=int, default=5)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    frictions = [float(f) for f in args.frictions.split(",")]
    methods = ["full_history", "stateless", "sliding_w2", "cei_ours", "cei_no_causal", "oracle_epoch"]

    if args.dry_run:
        agent = RealQwenMultiTurnRUA("DRY_RUN", dry_run=True)
        model_label = "DRY_RUN_CPU"
    else:
        mp = Path(args.model_path)
        if not (mp / "config.json").exists():
            # Fallback glob in ms_cache
            cands = list(Path("/root/gpufree-data/ms_cache").rglob("Qwen*3*4B*/config.json"))
            mp = cands[0].parent if cands else mp
        agent = RealQwenMultiTurnRUA(str(mp), dry_run=False)
        model_label = str(mp)

    report: Dict[str, Any] = {
        "experiment": "FRONTIER-01 (RUA-04 / CEI-RUA) Physical Use-After-Free Pilot",
        "model": model_label,
        "precision": "FP32",
        "frictions": frictions,
        "seeds": seeds,
        "episodes_per_cell": args.episodes_per_cell,
        "by_friction": {},
        "overall": {},
    }
    all_res: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

    for mu in frictions:
        env = MuJoCoSlidableEnv(friction=mu)
        cell: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
        for seed in seeds:
            rng = np.random.default_rng(int(mu * 1000) * 100 + seed)
            for ep in range(args.episodes_per_cell):
                obj_xy = np.array([rng.uniform(-0.10, 0.10), rng.uniform(-0.08, 0.08)], dtype=np.float64)
                ang = rng.uniform(0.0, 2.0 * math.pi)
                mag = rng.uniform(0.0155, 0.0215)
                bias = np.array([mag * math.cos(ang), mag * math.sin(ang)], dtype=np.float64)
                for m in methods:
                    r = run_episode(env, agent, m, obj_xy, bias, seed_ep=seed * 100 + ep, max_turns=args.max_turns)
                    r["seed"] = seed
                    r["ep"] = ep
                    cell[m].append(r)
                    all_res[m].append(r)

        sum_mu = {}
        for m in methods:
            rs = cell[m]
            slid = [r for r in rs if r["had_slide"]]
            pst = sum(r["post_slide_turns"] for r in rs)
            gh = sum(r["ghost_revisits"] for r in rs)
            sum_mu[m] = {
                "sr": round(float(np.mean([r["success"] for r in rs])), 4),
                "pcrr": round(float(np.mean([r["success"] for r in slid])) if slid else 0.0, 4),
                "ghost_revisit_rate": round(gh / max(1, pst), 4),
                "avg_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in rs])), 1),
                "avg_turns": round(float(np.mean([r["turns"] for r in rs])), 2),
            }
        report["by_friction"][f"mu={mu:.2f}"] = sum_mu
        print(f"[mu={mu:.2f}] " + " | ".join(
            f"{m}={sum_mu[m]['sr']*100:.1f}%(pcrr={sum_mu[m]['pcrr']*100:.0f}%,gh={sum_mu[m]['ghost_revisit_rate']*100:.0f}%)"
            for m in methods
        ), flush=True)

    for m in methods:
        rs = all_res[m]
        slid = [r for r in rs if r["had_slide"]]
        pst = sum(r["post_slide_turns"] for r in rs)
        gh = sum(r["ghost_revisits"] for r in rs)
        report["overall"][m] = {
            "n_eps": len(rs),
            "sr": round(float(np.mean([r["success"] for r in rs])), 4),
            "n_slid": len(slid),
            "pcrr": round(float(np.mean([r["success"] for r in slid])) if slid else 0.0, 4),
            "ghost_revisit_rate": round(gh / max(1, pst), 4),
            "avg_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in rs])), 1),
            "avg_turns": round(float(np.mean([r["turns"] for r in rs])), 2),
            "avg_llm_s": round(float(np.mean([r["llm_time_s"] for r in rs])), 2),
        }

    fh = report["overall"]["full_history"]
    st = report["overall"]["stateless"]
    ours = report["overall"]["cei_ours"]
    nc = report["overall"]["cei_no_causal"]
    d_fh = (ours["sr"] - fh["sr"]) * 100.0
    d_st = (ours["sr"] - st["sr"]) * 100.0
    d_nc = (ours["sr"] - nc["sr"]) * 100.0
    report["go_nogo"] = {
        "delta_sr_vs_full_history_pp": round(d_fh, 2),
        "delta_sr_vs_stateless_pp": round(d_st, 2),
        "delta_sr_vs_cei_no_causal_pp": round(d_nc, 2),
        "delta_pcrr_vs_full_history_pp": round((ours["pcrr"] - fh["pcrr"]) * 100.0, 2),
        "ghost_rate_full_vs_ours": [fh["ghost_revisit_rate"], ours["ghost_revisit_rate"]],
        "verdict": "GO" if (d_fh >= 12.0 and d_st >= 12.0) else "REVIEW_OR_STOP",
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== RUA-04 OVERALL ===", json.dumps(report["go_nogo"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
