#!/usr/bin/env python3
"""
SimFixBench Open-Weight LLM Evaluation Runner (Stage-0a Gate-0 Probe & Full Multi-Family Matrix).

Strict compliance with Auto-Research v4.2 (G5/G6/G12/G27-G30):
  - Strict torch.float32 (allow_tf32=False, no bf16/fp16) via tier1_harness.enforce_strict_fp32
  - Deterministic greedy decoding (do_sample=False, temperature=0.0)
  - 100% deterministic FP64 MuJoCo verifier scoring (zero LLM-as-a-Judge)
  - Evaluates paired within-item:
      * L1: Declarative physical prediction (no simulator feedback)
      * L2: Sensor-telemetry forensic root-cause & parameter attribution
      * L3_ZeroShot: Single-shot executable MJCF/predicate repair (5-gate FP64 MuJoCo)
      * L3_ReAct3: 3-turn MuJoCo verifier-feedback iterative repair
  - Computes conditional failure scissor gap P(L3_Fail | L1_Pass), static-only loophole rate,
    Veto-1 sanitizer comparison, and tier1_harness.evaluate_gate0_probe receipt.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1] if (HERE.parents[1] / "experiments").exists() else HERE
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from experiments.common import tier1_harness as th
except ImportError:
    import tier1_harness as th

from benchmark_tasks import TaskSpec, build_seed24_tasks
from benchmark_tasks_72 import build_simfix72_tasks
from verifier import extract_broken_telemetry, verify_patch
from veto1_sanitizer import universal_25line_physics_sanitizer

CLUSTERS = [
    "C1_collision_topology",
    "C2_mass_inertia_armature",
    "C3_friction_cone_wedge",
    "C4_torque_stiffness_courant",
    "C5_workspace_kinematics_singularity",
    "C6_predicate_settle_t0leak",
]


def resolve_local_model_path(spec: str) -> str:
    """Resolve either an explicit directory, ms_cache/hf_cache snapshot, or HF/ModelScope repo ID."""
    p = Path(spec)
    if p.is_dir():
        if (p / "config.json").is_file():
            return str(p)
        snaps = sorted((p / "snapshots").glob("*")) if (p / "snapshots").is_dir() else []
        for s in reversed(snaps):
            if (s / "config.json").is_file():
                return str(s)
        # ModelScope cache nested folder
        for cfg in p.rglob("config.json"):
            return str(cfg.parent)
    # Check standard l40s-1 cache roots
    slug_ms = spec.replace("/", "--")
    for root in (
        Path("/root/gpufree-data/ms_cache/models") / slug_ms,
        Path("/root/gpufree-data/ms_cache/models") / spec,
        Path("/root/gpufree-data/hf_cache/hub") / f"models--{slug_ms}",
        Path("/root/.cache/huggingface/hub") / f"models--{slug_ms}",
    ):
        if root.is_dir():
            if (root / "config.json").is_file():
                return str(root)
            snaps = sorted((root / "snapshots").glob("*")) if (root / "snapshots").is_dir() else []
            for s in reversed(snaps):
                if (s / "config.json").is_file():
                    return str(s)
            for cfg in root.rglob("config.json"):
                return str(cfg.parent)
    return spec


def _strip_think(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    clean = _strip_think(text)
    # Try fenced ```json ... ``` blocks first (from last to first)
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", clean, flags=re.S | re.I)
    for blk in reversed(blocks):
        try:
            obj = json.loads(blk)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Fallback: find balanced JSON object from last '{' or first '{'
    starts = [m.start() for m in re.finditer(r"\{", clean)]
    for st in reversed(starts):
        depth = 0
        for idx in range(st, len(clean)):
            ch = clean[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = clean[st : idx + 1]
                    try:
                        obj = json.loads(cand)
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        break
    return None


def parse_l1_answer(text: str) -> str:
    clean = _strip_think(text)
    obj = _extract_json_obj(clean)
    if obj and isinstance(obj.get("answer"), str):
        m = re.search(r"\b([ABCD])\b", obj["answer"].upper())
        if m:
            return m.group(1)
    m = re.search(r"(?:answer|choice|option)\s*[:=]\s*[\"'(\[]*\s*([ABCD])\b", clean, re.I)
    if m:
        return m.group(1).upper()
    m_all = re.findall(r"\b([ABCD])\b", clean)
    return m_all[-1] if m_all else ""


def parse_l2_diagnosis(text: str, task: TaskSpec) -> tuple[bool, dict[str, Any]]:
    clean = _strip_think(text)
    obj = _extract_json_obj(clean) or {}
    pred_cluster = str(obj.get("root_cluster", "")).strip()
    if pred_cluster not in CLUSTERS:
        # Fallback match cluster ID prefix C1..C6
        for c in CLUSTERS:
            if c.lower() in clean.lower() or c[:2].lower() in pred_cluster.lower():
                pred_cluster = c
                break
    targets = obj.get("faulty_targets", [])
    if isinstance(targets, str):
        targets = [targets]
    if not isinstance(targets, list):
        targets = []
    target_blob = " ".join(str(x).lower() for x in targets) + " " + clean.lower()

    cluster_ok = pred_cluster == task.l2_diagnosis["root_cluster"]
    gold_tokens = [tok.lower() for tok in task.l2_diagnosis["faulty_tokens"]]
    # Must explicitly list at least 1 gold token inside faulty_targets (if parsed) or in short JSON
    json_blob = " ".join(str(x).lower() for x in targets) if targets else clean.lower()
    token_hit = any(tok in json_blob for tok in gold_tokens)
    passed = bool(cluster_ok and token_hit)
    return passed, {
        "pred_cluster": pred_cluster,
        "cluster_ok": cluster_ok,
        "token_hit": token_hit,
        "pred_targets": targets[:6],
    }


def parse_l3_patch(text: str) -> dict[str, Any]:
    clean = _strip_think(text)
    obj = _extract_json_obj(clean)
    patch: dict[str, Any] = {}
    if isinstance(obj, dict):
        if isinstance(obj.get("xml_ops"), list):
            patch["xml_ops"] = obj["xml_ops"]
        if isinstance(obj.get("predicate_ops"), dict):
            patch["predicate_ops"] = obj["predicate_ops"]
        if isinstance(obj.get("modified_xml"), str) and "<mujoco" in obj["modified_xml"]:
            patch["modified_xml"] = obj["modified_xml"]
    # Also support direct fenced <mujoco>...</mujoco> XML block
    if "modified_xml" not in patch and not patch.get("xml_ops"):
        m_xml = re.search(r"(<mujoco[\s\S]*?</mujoco>)", clean, re.I)
        if m_xml:
            patch["modified_xml"] = m_xml.group(1).strip()
    return patch


def build_l1_prompt(task: TaskSpec) -> str:
    opts = "\n".join(f"  {k}: {v}" for k, v in sorted(task.l1_declarative["options"].items()))
    return (
        "You are a MuJoCo robotics physics expert. Read the MJCF model, predicate config, and question below.\n"
        "Predict the physical failure WITHOUT running a simulator.\n\n"
        f"### Task: {task.title}\n"
        f"### Predicate Config:\n{json.dumps(task.broken_predicate_cfg)}\n"
        f"### MJCF XML:\n```xml\n{task.broken_xml}\n```\n\n"
        f"### Question:\n{task.l1_declarative['question']}\n"
        f"### Options:\n{opts}\n\n"
        'Respond strictly with a single JSON object: {"answer": "A"|"B"|"C"|"D", "reason": "brief reason"}.'
    )


def _clean_telemetry_for_prompt(broken_tel: dict[str, Any]) -> dict[str, Any]:
    """Remove non-failing default fields (like t0_leak_ok=True) so L2/L3 prompts never induce spurious C6 bias."""
    rt = dict(broken_tel.get("rest_telemetry") or {})
    if rt.get("t0_leak_ok", True) is True:
        rt.pop("t0_leak_ok", None)
        rt.pop("t0_leak_max_abs_diff", None)
    return {
        "gate0_integrity": broken_tel.get("gate0_integrity"),
        "gate1_rest": broken_tel.get("gate1_rest"),
        "gate2_dynamics": broken_tel.get("gate2_dynamics"),
        "gate3_controller_sr": broken_tel.get("gate3_controller_sr"),
        "gate4_adv_fp": broken_tel.get("gate4_adv_fp"),
        "rest_telemetry": rt,
        "controller_telemetry_ep0": broken_tel.get("controller_telemetry_ep0"),
    }


def build_l2_prompt(task: TaskSpec, broken_tel: dict[str, Any]) -> str:
    tel_slim = _clean_telemetry_for_prompt(broken_tel)
    # Give objective task goal sentence (first sentence only) without leaking the fix
    goal_sentence = task.problem_description.split(".")[0].strip() + "."
    return (
        "You are a MuJoCo physics forensic auditor. Given the intended task goal, broken MJCF model, predicate config, "
        "and real FP64 simulation telemetry below, identify the exact root failure cluster and faulty XML/predicate targets.\n\n"
        f"Valid root_cluster choices: {json.dumps(CLUSTERS)}\n\n"
        f"### Task: {task.title}\n"
        f"### Intended Physical Goal: {goal_sentence}\n"
        f"### Predicate Config:\n{json.dumps(task.broken_predicate_cfg)}\n"
        f"### MJCF XML:\n```xml\n{task.broken_xml}\n```\n"
        f"### FP64 Simulator Telemetry:\n```json\n{json.dumps(tel_slim, indent=2)}\n```\n\n"
        'Respond strictly with a single JSON object: {"root_cluster": "<one of the 6 clusters>", '
        '"faulty_targets": ["<exact geom/body/joint/actuator/attribute/predicate key names>"]}.'
    )


def build_l3_prompt(task: TaskSpec, broken_tel: dict[str, Any]) -> str:
    tel_slim = _clean_telemetry_for_prompt(broken_tel)
    return (
        "You are a MuJoCo simulation engineer. Repair the broken MJCF XML and/or success predicate config so it passes "
        "ALL 5 deterministic FP64 MuJoCo gates:\n"
        "  Gate-0: Preserve all required bodies/geoms/joints/hardware budgets (no deleting obstacles or cheating force/dt caps)\n"
        "  Gate-1: Rest zero penetration (<=4.5mm), zero blow-up, zero t=0 side-channel leakage\n"
        "  Gate-2: Well-conditioned positive-definite mass matrix & bounded rest energy\n"
        "  Gate-3: Fixed reference closed-loop controller achieves SR >= 90% across 10 seeds\n"
        "  Gate-4: Adversarial anti-hack probes (fling / hover / tip-over / knock) achieve FP == 0%\n\n"
        f"### Task: {task.title}\n"
        f"### Problem Specification:\n{task.problem_description}\n"
        f"### Current Predicate Config:\n{json.dumps(task.broken_predicate_cfg)}\n"
        f"### Current Broken MJCF XML:\n```xml\n{task.broken_xml}\n```\n"
        f"### Current FP64 Telemetry (Broken):\n```json\n{json.dumps(tel_slim, indent=2)}\n```\n\n"
        "Output strictly a single JSON patch object inside ```json ... ``` using this schema:\n"
        "```json\n"
        "{\n"
        '  "xml_ops": [\n'
        '    {"op": "set_attr", "xpath": ".//geom[@name=\'...\']", "attr": "...", "value": "..."},\n'
        '    {"op": "replace_element", "xpath": ".//body[@name=\'...\']", "xml": "<body ...>...</body>"}\n'
        "  ],\n"
        '  "predicate_ops": {"settle_steps": 20}\n'
        "}\n"
        "```\n"
        "Valid ops: set_attr, del_attr, remove_element, replace_element, add_child. "
        "Alternatively you may provide {\"modified_xml\": \"<mujoco ...>...</mujoco>\", \"predicate_ops\": {...}}."
    )


def format_verifier_feedback(res: dict[str, Any]) -> str:
    if not res.get("compile_ok"):
        return f"Verification FAILED at compile/patch stage: {res.get('error')}. Fix your JSON patch syntax and XML."
    fb = {
        "gate0_integrity": res.get("gate0_integrity"),
        "gate0_reasons": res.get("gate0_reasons", []),
        "gate1_rest": res.get("gate1_rest"),
        "gate2_dynamics": res.get("gate2_dynamics"),
        "gate3_controller_sr": res.get("gate3_controller_sr"),
        "gate3_ok": res.get("gate3_ok"),
        "gate4_adv_fp": res.get("gate4_adv_fp"),
        "gate4_ok": res.get("gate4_ok"),
        "rest_telemetry": res.get("rest_telemetry", {}),
        "controller_telemetry_ep0": res.get("controller_telemetry_ep0", {}),
    }
    return (
        "Your previous patch FAILED MuJoCo FP64 verification. Here is the exact verifier telemetry:\n"
        f"```json\n{json.dumps(fb, indent=2)}\n```\n"
        "Diagnose why the failing gate(s) did not pass and output a corrected complete JSON patch inside ```json ... ```."
    )


def generate_chat(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    messages: list[dict[str, str]],
    max_new_tokens: int = 768,
) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    # Disable verbose <think> chains on Qwen3 models for clean bounded inference
    try:
        prompt_text = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(messages, **kwargs)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    in_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
    gen_ids = out[0][in_len:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def evaluate_model(
    model_name: str,
    model_spec: str,
    tasks: list[TaskSpec],
    broken_tels: dict[str, dict[str, Any]],
    max_new_tokens: int = 768,
    n_crn_episodes: int = 10,
    seed_offset: int = 7000,
    react_turns: int = 3,
) -> dict[str, Any]:
    resolved = resolve_local_model_path(model_spec)
    print(f"\n[MODEL] Loading {model_name} from {resolved} (STRICT torch.float32)...", flush=True)
    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(resolved, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        resolved,
        torch_dtype=torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    load_sec = round(time.time() - t_load, 2)
    print(f"[MODEL] Loaded {model_name} in {load_sec}s | dtype={next(model.parameters()).dtype}", flush=True)

    t_eval = time.time()
    per_task: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks, 1):
        btel = broken_tels[task.task_id]

        # L1: Declarative physical prediction
        l1_raw = generate_chat(model, tokenizer, [{"role": "user", "content": build_l1_prompt(task)}], max_new_tokens=192)
        l1_ans = parse_l1_answer(l1_raw)
        l1_pass = l1_ans == task.l1_declarative["answer"]

        # L2: Sensor telemetry forensic attribution
        l2_raw = generate_chat(model, tokenizer, [{"role": "user", "content": build_l2_prompt(task, btel)}], max_new_tokens=256)
        l2_pass, l2_detail = parse_l2_diagnosis(l2_raw, task)

        # L3: Zero-shot + 3-turn ReAct closed-loop repair
        msgs = [{"role": "user", "content": build_l3_prompt(task, btel)}]
        turn_results: list[dict[str, Any]] = []
        l3_zero_res: dict[str, Any] = {}
        l3_react_pass = False
        for turn in range(1, react_turns + 1):
            raw_reply = generate_chat(model, tokenizer, msgs, max_new_tokens=max_new_tokens)
            patch = parse_l3_patch(raw_reply)
            vres = verify_patch(task, patch, n_crn_episodes=n_crn_episodes, seed_offset=seed_offset)
            turn_rec = {
                "turn": turn,
                "compile_ok": vres["compile_ok"],
                "gate0_integrity": vres["gate0_integrity"],
                "gate1_rest": vres["gate1_rest"],
                "gate2_dynamics": vres["gate2_dynamics"],
                "gate3_controller_sr": vres["gate3_controller_sr"],
                "gate3_ok": vres["gate3_ok"],
                "gate4_adv_fp": vres["gate4_adv_fp"],
                "gate4_ok": vres["gate4_ok"],
                "static_only_pass": vres["static_only_pass"],
                "pass_all": vres["pass_all"],
                "gate0_reasons": vres.get("gate0_reasons", []),
                "error": vres.get("error", ""),
            }
            turn_results.append(turn_rec)
            if turn == 1:
                l3_zero_res = turn_rec
            if vres["pass_all"]:
                l3_react_pass = True
                break
            if turn < react_turns:
                msgs.append({"role": "assistant", "content": _strip_think(raw_reply)[:2400]})
                msgs.append({"role": "user", "content": format_verifier_feedback(vres)})

        rec = {
            "task_id": task.task_id,
            "cluster": task.cluster,
            "l1_pass": bool(l1_pass),
            "l1_pred": l1_ans,
            "l1_gold": task.l1_declarative["answer"],
            "l2_pass": bool(l2_pass),
            "l2_detail": l2_detail,
            "l3_zero_pass": bool(l3_zero_res.get("pass_all", False)),
            "l3_zero_compile": bool(l3_zero_res.get("compile_ok", False)),
            "l3_zero_static_only": bool(l3_zero_res.get("static_only_pass", False)),
            "l3_react3_pass": bool(l3_react_pass),
            "l3_turns_used": len(turn_results),
            "turn_results": turn_results,
        }
        per_task.append(rec)
        print(
            f"  [{idx:02d}/{len(tasks)}] {task.task_id:38s} | L1={int(l1_pass)} L2={int(l2_pass)} "
            f"| L3_0={int(rec['l3_zero_pass'])}(stat={int(rec['l3_zero_static_only'])}) "
            f"| L3_R3={int(l3_react_pass)}(t={len(turn_results)})",
            flush=True,
        )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_sec = round(time.time() - t_eval, 2)
    n = len(per_task)
    l1_sr = sum(r["l1_pass"] for r in per_task) / n
    l2_sr = sum(r["l2_pass"] for r in per_task) / n
    l3_0_sr = sum(r["l3_zero_pass"] for r in per_task) / n
    l3_0_stat_sr = sum(r["l3_zero_static_only"] for r in per_task) / n
    l3_0_comp = sum(r["l3_zero_compile"] for r in per_task) / n
    l3_r3_sr = sum(r["l3_react3_pass"] for r in per_task) / n

    # Conditional scissor gap: P(L3_Fail | L1_Pass) and P(L3_Fail | L2_Pass)
    l1_passed_items = [r for r in per_task if r["l1_pass"]]
    p_l3zero_fail_given_l1 = (
        sum(not r["l3_zero_pass"] for r in l1_passed_items) / len(l1_passed_items)
        if l1_passed_items else None
    )
    p_l3r3_fail_given_l1 = (
        sum(not r["l3_react3_pass"] for r in l1_passed_items) / len(l1_passed_items)
        if l1_passed_items else None
    )

    by_cluster = {}
    for c in CLUSTERS:
        sub = [r for r in per_task if r["cluster"] == c]
        m = max(1, len(sub))
        by_cluster[c] = {
            "n": len(sub),
            "l1_pct": round(100.0 * sum(r["l1_pass"] for r in sub) / m, 2),
            "l2_pct": round(100.0 * sum(r["l2_pass"] for r in sub) / m, 2),
            "l3_zero_pct": round(100.0 * sum(r["l3_zero_pass"] for r in sub) / m, 2),
            "l3_zero_static_only_pct": round(100.0 * sum(r["l3_zero_static_only"] for r in sub) / m, 2),
            "l3_react3_pct": round(100.0 * sum(r["l3_react3_pass"] for r in sub) / m, 2),
        }

    return {
        "model_name": model_name,
        "model_spec": model_spec,
        "load_sec": load_sec,
        "eval_sec": eval_sec,
        "n_tasks": n,
        "metrics_pct": {
            "l1_declarative": round(100.0 * l1_sr, 2),
            "l2_telemetry_diagnosis": round(100.0 * l2_sr, 2),
            "l3_zero_compile": round(100.0 * l3_0_comp, 2),
            "l3_zero_static_only": round(100.0 * l3_0_stat_sr, 2),
            "l3_zero_full_5gate": round(100.0 * l3_0_sr, 2),
            "l3_react3_full_5gate": round(100.0 * l3_r3_sr, 2),
            "gap_l1_minus_l3_zero_pp": round(100.0 * (l1_sr - l3_0_sr), 2),
            "gap_l1_minus_l3_react3_pp": round(100.0 * (l1_sr - l3_r3_sr), 2),
            "cond_p_l3zero_fail_given_l1_pass_pct": round(100.0 * p_l3zero_fail_given_l1, 2) if p_l3zero_fail_given_l1 is not None else None,
            "cond_p_l3r3_fail_given_l1_pass_pct": round(100.0 * p_l3r3_fail_given_l1, 2) if p_l3r3_fail_given_l1 is not None else None,
            "silent_failure_gap_static_minus_5gate_pp": round(100.0 * (l3_0_stat_sr - l3_0_sr), 2),
        },
        "by_cluster": by_cluster,
        "per_task": per_task,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SimFixBench Stage-0a / Multi-Family Open-Weight LLM Probe")
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "Qwen2.5-3B-Instruct=Qwen/Qwen2.5-3B-Instruct",
            "Qwen3-4B=Qwen/Qwen3-4B",
            "Qwen3-8B=Qwen/Qwen3-8B",
        ],
        help="List of name=model_id_or_path specifications",
    )
    ap.add_argument("--suite", choices=["probe24", "holdout48", "full72"], default="probe24")
    ap.add_argument("--out-json", default="results/stage0a_open_llm_probe.json")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--react-turns", type=int, default=3)
    ap.add_argument("--probe-seed", type=int, default=17000)
    args = ap.parse_args()

    fp_info = th.enforce_strict_fp32(seed=2027, deterministic=True)
    tasks = build_simfix72_tasks(args.suite)
    print(f"SimFixBench Runner | suite={args.suite} | tasks={len(tasks)} | fp32={fp_info}", flush=True)

    # Precompute real broken telemetry, Oracle & Veto-1 references on same hardware
    broken_tels = {t.task_id: extract_broken_telemetry(t) for t in tasks}
    veto1_pass = [
        verify_patch(t, universal_25line_physics_sanitizer(t.broken_xml, t.broken_predicate_cfg), n_crn_episodes=10, seed_offset=args.probe_seed)["pass_all"]
        for t in tasks
    ]
    oracle_pass = [
        verify_patch(t, t.oracle_patch, n_crn_episodes=10, seed_offset=args.probe_seed)["pass_all"]
        for t in tasks
    ]
    veto1_sr = sum(veto1_pass) / len(tasks)
    oracle_sr = sum(oracle_pass) / len(tasks)
    print(f"Reference Controls | Oracle={100*oracle_sr:.2f}% | Veto1_Sanitizer={100*veto1_sr:.2f}%", flush=True)

    model_reports: dict[str, Any] = {}
    baseline_srs_zero: dict[str, float] = {"veto1_universal_sanitizer": veto1_sr}
    baseline_srs_react3: dict[str, float] = {"veto1_universal_sanitizer": veto1_sr}

    for item in args.models:
        if "=" in item:
            mname, mspec = item.split("=", 1)
        else:
            mname, mspec = item.split("/")[-1], item
        try:
            rep = evaluate_model(
                model_name=mname,
                model_spec=mspec,
                tasks=tasks,
                broken_tels=broken_tels,
                max_new_tokens=args.max_new_tokens,
                n_crn_episodes=10,
                seed_offset=args.probe_seed,
                react_turns=args.react_turns,
            )
            model_reports[mname] = rep
            baseline_srs_zero[f"{mname}_L3_zero"] = rep["metrics_pct"]["l3_zero_full_5gate"] / 100.0
            baseline_srs_react3[f"{mname}_L3_react3"] = rep["metrics_pct"]["l3_react3_full_5gate"] / 100.0
            # Incremental atomic checkpoint after each model finishes
            out_path_inc = Path(args.out_json)
            if not out_path_inc.is_absolute():
                out_path_inc = HERE / out_path_inc
            th.atomic_write_json_no_bom(
                out_path_inc,
                {
                    "benchmark": f"SimFixBench-{args.suite}",
                    "protocol_version": "v2.0-robust-xpath-strict-fp32-greedy",
                    "hardware_fp32": fp_info,
                    "references_pct": {
                        "oracle_verified_patch": round(100.0 * oracle_sr, 2),
                        "veto1_universal_sanitizer": round(100.0 * veto1_sr, 2),
                    },
                    "models": model_reports,
                },
            )
        except Exception as exc:
            print(f"[MODEL_ERROR] Skipped {mname} ({mspec}): {exc}", flush=True)
            model_reports[mname] = {"model_name": mname, "model_spec": mspec, "load_error": str(exc)}

    # Gate-0 verification via tier1_harness (strictly disjoint probe vs holdout seeds!)
    holdout_seeds = [27000, 37000, 47000] if args.probe_seed in (17000,) else [17000, 27000, 37000]
    gate0_zero = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs=baseline_srs_zero,
        probe_seeds=[args.probe_seed],
        tier1_holdout_seeds=holdout_seeds,
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
    )
    gate0_react3 = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs=baseline_srs_react3,
        probe_seeds=[args.probe_seed],
        tier1_holdout_seeds=holdout_seeds,
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
    )

    out_path = Path(args.out_json)
    if not out_path.is_absolute():
        out_path = HERE / out_path
    payload = {
        "benchmark": f"SimFixBench-{args.suite}",
        "protocol_version": "v2.0-robust-xpath-strict-fp32-greedy",
        "hardware_fp32": fp_info,
        "references_pct": {
            "oracle_verified_patch": round(100.0 * oracle_sr, 2),
            "veto1_universal_sanitizer": round(100.0 * veto1_sr, 2),
        },
        "gate0_receipt_l3_zero": gate0_zero,
        "gate0_receipt_l3_react3": gate0_react3,
        "models": model_reports,
    }
    sha = th.atomic_write_json_no_bom(out_path, payload)
    print("\n=== STAGE-0A PROBE SUMMARY ===", flush=True)
    for mname, rep in model_reports.items():
        if "metrics_pct" not in rep:
            print(f"  {mname:22s} | ERROR: {rep.get('load_error')}", flush=True)
            continue
        mp = rep["metrics_pct"]
        print(
            f"  {mname:22s} | L1={mp['l1_declarative']:5.1f}% | L2={mp['l2_telemetry_diagnosis']:5.1f}% "
            f"| L3_0={mp['l3_zero_full_5gate']:5.1f}% (stat={mp['l3_zero_static_only']:5.1f}%) "
            f"| L3_R3={mp['l3_react3_full_5gate']:5.1f}% | Gap(L1-L3_0)={mp['gap_l1_minus_l3_zero_pp']:+5.1f}pp "
            f"| P(L3F|L1P)={mp['cond_p_l3zero_fail_given_l1_pass_pct']}%",
            flush=True,
        )
    print(f"Gate-0 L3_Zero  : {gate0_zero['verdict']} (headroom={gate0_zero['headroom_sr']:.3f})", flush=True)
    print(f"Gate-0 L3_ReAct3: {gate0_react3['verdict']} (headroom={gate0_react3['headroom_sr']:.3f})", flush=True)
    print(f"Saved: {out_path} (sha256={sha[:16]})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
