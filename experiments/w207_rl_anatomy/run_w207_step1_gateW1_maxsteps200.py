#!/usr/bin/env python3
"""
W2-07 Rebuild Step 1 — Gate W1: Anti-Timeout-Mirage Evaluation at max_steps=200 (Strict FP32 CRN)
=================================================================================================
Directly executes `docs/handoff/2026-12-13_w207_rebuild_task_guide.md` Section 3 Step 1 (~1.5h pure eval,
zero training) to test whether the MetaWorld-MT50 gains observed at `max_steps=100` survive when the step
budget is doubled to `max_steps=200` (where SFT also receives extra execution time).

Evaluates ALL 5 existing weights under ONE identical paired-CRN strict-FP32 evaluator (50 tasks x 2 trials
= 100 unique initial states):
  1. sft               (Frozen RLinf Pi0.5 MetaWorld SFT)
  2. flowsde_full      (Official 8-GPU RLinf Pi0.5 MetaWorld Flow-SDE RL)
  3. sde_timemod_only  (TimeMod-only graft: 1_time_mlp + 2_expert_adaRMS_ln)
  4. sde_anti_timemod  (Anti-TimeMod graft: all non-TimeMod expert deltas)
  5. p92b_ttable_iter45 (Single-GPU 568K T-Table adapter loaded onto frozen SFT)

Built-in PLAYBOOK v4.0 Forensic Gates (G1, G3, G6, G7, G21, G24):
  - 0-GPU --unit_test (U1-U5: Gate W1 GO/STOP fuse, 50-task clustered bootstrap CI, FP32 validator, BOM-free JSON)
  - Strict FP32 verification across ALL parameters and ALL floating-point buffers
  - G6: Deterministic zero-noise cross-seed invariance assertion + unique_init_states == 100 assertion
  - Exact paired max_steps<=100 vs max_steps<=200 breakdown + per-arm timeout failure fraction & step stats
  - 50-task clustered bootstrap 95% CIs + exact two-sided paired McNemar tests
  - Explicit torch.cuda.max_memory_allocated() & max_memory_reserved() logging
  - Hard Gate W1 Stop-Loss Verdict (PASS_GO_STEP2 vs STOP_TIMEOUT_MIRAGE)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

SFT_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi05_mw_sft"
SDE_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi05_mw_flowsde"
NOISE_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi05_mw_flownoise"
TTABLE_PT_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/results/ttable_rl_568k_adapter_fp32.pt"
TOKENIZER_DEFAULT = "/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model"


def atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    numer = sum(math.comb(n, i) for i in range(k + 1))
    return float(min(1.0, 2.0 * numer / float(1 << n)))


def task_clustered_bootstrap_ci(
    ep_a: List[Dict[str, Any]],
    ep_b: List[Dict[str, Any]],
    n_boot: int = 5000,
    seed: int = 2027,
) -> Dict[str, Any]:
    """50-task clustered paired bootstrap 95% CI for SR(A) - SR(B) in percentage points."""
    map_a = {e["ep_key"]: bool(e["success"]) for e in ep_a}
    map_b = {e["ep_key"]: bool(e["success"]) for e in ep_b}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    by_task: Dict[str, List[float]] = {}
    for k in common:
        tname = k.split("|")[0]
        by_task.setdefault(tname, []).append(100.0 * (float(map_a[k]) - float(map_b[k])))
    task_means = np.array([float(np.mean(v)) for _, v in sorted(by_task.items())], dtype=np.float64)
    n_tasks = len(task_means)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_tasks, size=(n_boot, n_tasks))
    boot_means = task_means[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    n10 = sum(1 for k in common if map_a[k] and not map_b[k])
    n01 = sum(1 for k in common if (not map_a[k]) and map_b[k])
    return {
        "n_pairs": len(common),
        "n_tasks": n_tasks,
        "delta_pooled_pp": round(float(np.mean(task_means)), 2),
        "ci95_task_clustered_pp": [round(float(lo), 2), round(float(hi), 2)],
        "wins": n10,
        "losses": n01,
        "mcnemar_p": round(exact_mcnemar_two_sided(n10, n01), 6),
    }


def summarize_arm_episodes(
    method_name: str,
    episodes: List[Dict[str, Any]],
    difficulty_to_tasks: Dict[str, List[str]],
    max_steps: int,
    elapsed_s: float,
) -> Dict[str, Any]:
    n_tot = len(episodes)
    unique_keys = {e["ep_key"] for e in episodes}
    assert len(unique_keys) == n_tot, f"Duplicate initial states detected in {method_name}: {len(unique_keys)} != {n_tot}"

    n_ok = sum(1 for e in episodes if e["success"])
    n_ok_le100 = sum(1 for e in episodes if e["success"] and int(e["steps"]) <= 100)
    n_ok_101_200 = sum(1 for e in episodes if e["success"] and int(e["steps"]) > 100)
    fails = [e for e in episodes if not e["success"]]
    timeout_fails = [e for e in fails if int(e["steps"]) >= max_steps]
    succ_steps = [int(e["steps"]) for e in episodes if e["success"]]

    per_task: Dict[str, List[int]] = {}
    for e in episodes:
        per_task.setdefault(e["env_name"], []).append(int(e["success"]))
    per_task_sr = {k: 100.0 * sum(v) / len(v) for k, v in per_task.items()}

    tier_srs: Dict[str, float] = {}
    for tier, tnames in difficulty_to_tasks.items():
        vals = [per_task_sr[t] for t in tnames if t in per_task_sr]
        if vals:
            tier_srs[tier] = round(float(np.mean(vals)), 2)
    macro_sr = round(float(np.mean(list(tier_srs.values()))), 2) if tier_srs else round(100.0 * n_ok / max(1, n_tot), 2)

    return {
        "method": method_name,
        "n_total": n_tot,
        "unique_init_states": len(unique_keys),
        "n_success": n_ok,
        "pooled_sr_pct": round(100.0 * n_ok / max(1, n_tot), 2),
        "macro4_sr_pct": macro_sr,
        "tier_sr_pct": tier_srs,
        "virtual_le100_sr_pct": round(100.0 * n_ok_le100 / max(1, n_tot), 2),
        "rescued_in_101_200_count": n_ok_101_200,
        "n_fail": len(fails),
        "timeout_failure_count": len(timeout_fails),
        "timeout_failure_frac_pct": round(100.0 * len(timeout_fails) / max(1, len(fails)), 2) if fails else 0.0,
        "mean_success_steps": round(float(np.mean(succ_steps)), 2) if succ_steps else 0.0,
        "median_success_steps": round(float(np.median(succ_steps)), 2) if succ_steps else 0.0,
        "elapsed_s": round(elapsed_s, 2),
        "episodes": episodes,
    }


def evaluate_gate_w1(
    results_200: Dict[str, Dict[str, Any]],
    ref_100_delta_tm_pp: float = 31.0,
    ref_100_delta_tt_pp: float = 19.0,
) -> Dict[str, Any]:
    """
    Hard Gate W1 Anti-Timeout-Mirage Stop-Loss Decision (per 2026-12-13_w207_rebuild_task_guide.md §3 Step 1):
      - STOP_TIMEOUT_MIRAGE if:
          delta_tm_pp < 7.0 OR delta_tt_pp < 7.0
          OR (delta_tm_pp < 0.5 * ref_100_delta_tm_pp and delta_tm_pp < 12.0)
      - PASS_GO_STEP2 if:
          tm_recovery_pct >= 70.0 AND delta_tm_pp >= 12.0 AND delta_tt_pp >= 10.0
      - BORDERLINE_MANUAL_REVIEW otherwise.
    """
    sr_sft = float(results_200["sft"]["pooled_sr_pct"])
    sr_full = float(results_200["flowsde_full"]["pooled_sr_pct"])
    sr_tm = float(results_200["sde_timemod_only"]["pooled_sr_pct"])
    sr_anti = float(results_200["sde_anti_timemod"]["pooled_sr_pct"])
    sr_tt = float(results_200["p92b_ttable_iter45"]["pooled_sr_pct"])

    delta_full = round(sr_full - sr_sft, 2)
    delta_tm = round(sr_tm - sr_sft, 2)
    delta_anti = round(sr_anti - sr_sft, 2)
    delta_tt = round(sr_tt - sr_sft, 2)
    tm_rec = round(100.0 * delta_tm / max(1e-9, delta_full), 2) if delta_full > 0 else 0.0
    tt_rec = round(100.0 * delta_tt / max(1e-9, delta_full), 2) if delta_full > 0 else 0.0

    # Compare against virtual max_steps<=100 slice from the exact same episodes
    sft_v100 = float(results_200["sft"]["virtual_le100_sr_pct"])
    tm_v100 = float(results_200["sde_timemod_only"]["virtual_le100_sr_pct"])
    tt_v100 = float(results_200["p92b_ttable_iter45"]["virtual_le100_sr_pct"])
    same_rollout_delta_tm_100 = round(tm_v100 - sft_v100, 2)
    same_rollout_delta_tt_100 = round(tt_v100 - sft_v100, 2)

    if delta_tm < 7.0 or delta_tt < 7.0 or (delta_tm < 0.5 * ref_100_delta_tm_pp and delta_tm < 12.0):
        verdict = "STOP_TIMEOUT_MIRAGE"
        passed = False
    elif tm_rec >= 70.0 and delta_tm >= 12.0 and delta_tt >= 10.0:
        verdict = "PASS_GO_STEP2"
        passed = True
    else:
        verdict = "BORDERLINE_MANUAL_REVIEW"
        passed = False

    return {
        "verdict": verdict,
        "passed": passed,
        "sr_200_pct": {
            "sft": sr_sft,
            "flowsde_full": sr_full,
            "sde_timemod_only": sr_tm,
            "sde_anti_timemod": sr_anti,
            "p92b_ttable_iter45": sr_tt,
        },
        "delta_vs_sft_200_pp": {
            "flowsde_full": delta_full,
            "sde_timemod_only": delta_tm,
            "sde_anti_timemod": delta_anti,
            "p92b_ttable_iter45": delta_tt,
        },
        "recovery_of_full_rl_pct": {
            "sde_timemod_only": tm_rec,
            "p92b_ttable_iter45": tt_rec,
        },
        "same_rollout_virtual_100_delta_pp": {
            "sde_timemod_only": same_rollout_delta_tm_100,
            "p92b_ttable_iter45": same_rollout_delta_tt_100,
        },
        "historical_ref_100_delta_pp": {
            "sde_timemod_only": ref_100_delta_tm_pp,
            "p92b_ttable_iter45": ref_100_delta_tt_pp,
        },
        "sft_gain_100_to_200_pp": round(sr_sft - sft_v100, 2),
    }


def verify_strict_fp32_module(module: Any, float32_dtype: Any) -> Dict[str, Any]:
    n_p = 0
    for name, p in module.named_parameters():
        if p.is_floating_point():
            if p.dtype != float32_dtype:
                raise RuntimeError(f"Non-FP32 parameter: {name} ({p.dtype})")
            n_p += 1
    n_b = 0
    for name, b in module.named_buffers():
        if b.is_floating_point():
            if b.dtype != float32_dtype:
                raise RuntimeError(f"Non-FP32 float buffer: {name} ({b.dtype})")
            n_b += 1
    return {"n_params_checked": n_p, "n_float_buffers_checked": n_b, "fp32_verified": True}


def stream_extract_nonzero_deltas(
    sft_dir: pathlib.Path,
    sde_dir: pathlib.Path,
    classify_fn: Any,
    extra_prefixes: Tuple[str, ...] = ("value_head.", "noise_head."),
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    SAC P0-OOM Fix: Stream safetensors tensor-by-tensor so full 14.5 GB SFT/SDE dicts NEVER coexist in CPU RAM.
    Retains ONLY tensors with max_abs_diff > 0.0 (~1.2 GB Action Expert vs 14.5 GB full model) and builds
    zero-copy dict views for `sde_timemod_only` and `sde_anti_timemod`.
    """
    import torch
    from safetensors import safe_open

    sft_active: Dict[str, torch.Tensor] = {}
    deltas_sde: Dict[str, torch.Tensor] = {}
    n_total_compared = 0
    n_zero_skipped = 0
    vlm_max_abs = 0.0

    with safe_open(str(sft_dir / "model.safetensors"), framework="pt", device="cpu") as f_sft, safe_open(
        str(sde_dir / "model.safetensors"), framework="pt", device="cpu"
    ) as f_sde:
        sde_keys = set(f_sde.keys())
        for k in f_sft.keys():
            if k.startswith(extra_prefixes) or k not in sde_keys:
                continue
            v_sft = f_sft.get_tensor(k).to(dtype=torch.float32)
            v_sde = f_sde.get_tensor(k).to(dtype=torch.float32)
            n_total_compared += 1
            diff = v_sde - v_sft
            mad = float(diff.abs().max().item())
            if classify_fn(k) == "8_vlm_attn_mlp":
                vlm_max_abs = max(vlm_max_abs, mad)
            if mad > 0.0:
                sft_active[k] = v_sft.contiguous()
                deltas_sde[k] = diff.contiguous()
            else:
                n_zero_skipped += 1
            del v_sft, v_sde, diff

    gc.collect()
    tm_groups = {"1_time_mlp", "2_expert_adaRMS_ln"}
    sde_timemod_only = {k: v for k, v in deltas_sde.items() if classify_fn(k) in tm_groups}
    sde_anti_timemod = {k: v for k, v in deltas_sde.items() if classify_fn(k) not in tm_groups}
    active_mb = sum(t.numel() * 4 for t in sft_active.values()) / (1024.0 ** 2)
    delta_mb = sum(t.numel() * 4 for t in deltas_sde.values()) / (1024.0 ** 2)
    audit = {
        "n_total_compared": n_total_compared,
        "n_zero_skipped": n_zero_skipped,
        "n_nonzero_active": len(deltas_sde),
        "n_timemod_keys": len(sde_timemod_only),
        "n_anti_timemod_keys": len(sde_anti_timemod),
        "vlm_attn_mlp_max_abs_diff": vlm_max_abs,
        "cpu_sft_active_mib": round(active_mb, 1),
        "cpu_deltas_sde_mib": round(delta_mb, 1),
    }
    return sft_active, deltas_sde, sde_timemod_only, sde_anti_timemod, audit


def apply_active_graft_inplace(
    model: Any,
    sft_active: Dict[str, Any],
    delta_subset: Dict[str, Any],
    float32_dtype: Any,
) -> int:
    """Restore ONLY active non-zero-delta keys to `sft_active[k] (+ delta_subset[k])`, never touching frozen VLM."""
    params = dict(model.named_parameters())
    applied_delta = 0
    for k, base in sft_active.items():
        if k not in params:
            continue
        p = params[k]
        if k in delta_subset:
            val = (base + delta_subset[k]).to(device=p.device, dtype=float32_dtype)
            applied_delta += 1
        else:
            val = base.to(device=p.device, dtype=float32_dtype)
        p.data.copy_(val)
        assert p.dtype == float32_dtype, f"Non-FP32 param after active graft: {k}"
    expected = sum(1 for k in delta_subset if k in params)
    assert applied_delta == expected, f"Active graft key mismatch: applied={applied_delta} != expected={expected}"
    return applied_delta


def run_unit_tests() -> None:
    print("[W2-07 STEP 1 GATE-W1 UNIT TEST] Running U1-U5 (0-GPU verification)...")

    # U1: Gate W1 PASS_GO_STEP2 and STOP_TIMEOUT_MIRAGE
    def _mk_arm(sr: float, v100: float) -> Dict[str, Any]:
        return {"pooled_sr_pct": sr, "virtual_le100_sr_pct": v100}

    go_res = {
        "sft": _mk_arm(52.0, 42.0),
        "flowsde_full": _mk_arm(76.0, 72.0),
        "sde_timemod_only": _mk_arm(74.0, 74.0),
        "sde_anti_timemod": _mk_arm(60.0, 57.0),
        "p92b_ttable_iter45": _mk_arm(68.0, 61.0),
    }
    w1_go = evaluate_gate_w1(go_res)
    assert w1_go["passed"] is True and w1_go["verdict"] == "PASS_GO_STEP2", f"U1 GO failed: {w1_go}"

    stop_res = {
        "sft": _mk_arm(66.0, 42.0),
        "flowsde_full": _mk_arm(74.0, 72.0),
        "sde_timemod_only": _mk_arm(71.0, 74.0),
        "sde_anti_timemod": _mk_arm(67.0, 57.0),
        "p92b_ttable_iter45": _mk_arm(69.0, 61.0),
    }
    w1_stop = evaluate_gate_w1(stop_res)
    assert w1_stop["passed"] is False and w1_stop["verdict"] == "STOP_TIMEOUT_MIRAGE", f"U1 STOP failed: {w1_stop}"
    print(f"  [PASS U1] Gate W1 fuse verified: go={w1_go['verdict']} (rec={w1_go['recovery_of_full_rl_pct']['sde_timemod_only']}%), stop={w1_stop['verdict']}.")

    # U2: 50-task clustered bootstrap CI & exact two-sided McNemar
    ep_a, ep_b = [], []
    for t in range(50):
        for tr in range(2):
            ek = f"task_{t:02d}|e{tr:02d}"
            ep_a.append({"ep_key": ek, "env_name": f"task_{t:02d}", "success": (t < 35), "steps": 60 if t < 35 else 200})
            ep_b.append({"ep_key": ek, "env_name": f"task_{t:02d}", "success": (t < 20), "steps": 75 if t < 20 else 200})
    ci = task_clustered_bootstrap_ci(ep_a, ep_b, n_boot=1000, seed=7)
    assert ci["n_pairs"] == 100 and ci["n_tasks"] == 50 and ci["delta_pooled_pp"] == 30.0
    assert ci["ci95_task_clustered_pp"][0] > 15.0 and ci["wins"] == 30 and ci["losses"] == 0
    assert ci["mcnemar_p"] < 1e-6
    print(f"  [PASS U2] 50-task clustered bootstrap CI={ci['ci95_task_clustered_pp']} & McNemar p={ci['mcnemar_p']}.")

    # U3: summarize_arm_episodes timeout forensics & virtual_le100 split
    eps_u3 = [
        {"ep_key": "t0|e00", "env_name": "t0", "success": True, "steps": 80},
        {"ep_key": "t0|e01", "env_name": "t0", "success": True, "steps": 145},
        {"ep_key": "t1|e00", "env_name": "t1", "success": False, "steps": 200},
        {"ep_key": "t1|e01", "env_name": "t1", "success": False, "steps": 120},
    ]
    sm3 = summarize_arm_episodes("demo", eps_u3, {"easy": ["t0"], "hard": ["t1"]}, max_steps=200, elapsed_s=1.0)
    assert sm3["pooled_sr_pct"] == 50.0 and sm3["virtual_le100_sr_pct"] == 25.0
    assert sm3["rescued_in_101_200_count"] == 1 and sm3["timeout_failure_frac_pct"] == 50.0
    print("  [PASS U3] Timeout failure forensics & virtual max_steps<=100 split verified.")

    # U4: Strict FP32 validator
    class _T:
        def __init__(self, dt: str, fp: bool = True) -> None:
            self.dtype = dt
            self._fp = fp
        def is_floating_point(self) -> bool:
            return self._fp

    class _M:
        def __init__(self, pdt: str, bdt: str) -> None:
            self._p = [("w", _T(pdt, True))]
            self._b = [("b", _T(bdt, True)), ("i", _T("int64", False))]
        def named_parameters(self):
            return self._p
        def named_buffers(self):
            return self._b

    assert verify_strict_fp32_module(_M("float32", "float32"), "float32")["fp32_verified"] is True
    for bad in (_M("bfloat16", "float32"), _M("float32", "bfloat16")):
        hit = False
        try:
            verify_strict_fp32_module(bad, "float32")
        except RuntimeError:
            hit = True
        assert hit, "U4 failed to reject non-FP32"
    print("  [PASS U4] Strict FP32 parameter + floating-buffer validator verified.")

    # U5: Atomic BOM-free UTF-8 JSON write
    tmp_p = SCRIPT_DIR / "_unit_test_w207_gateW1_tmp.json"
    try:
        atomic_write_json(tmp_p, {"ok": True, "max_steps": 200})
        raw = tmp_p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf") and json.loads(raw.decode("utf-8"))["max_steps"] == 200
    finally:
        if tmp_p.exists():
            tmp_p.unlink()
    print("  [PASS U5] Atomic BOM-free UTF-8 JSON write verified.")

    # U6: SAC P0-OOM Fix — Active-only graft leaves frozen VLM untouched and round-trips cleanly to SFT
    class _FakeParam:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr.astype(np.float32).copy()
            self.dtype = "float32"
            self.device = "cpu"
            self.data = self

        def copy_(self, other: Any) -> None:
            self.arr = other.arr.copy()

        def to(self, device: Any = None, dtype: Any = None) -> "_FakeParam":
            return self

        def __add__(self, other: "_FakeParam") -> "_FakeParam":
            return _FakeParam(self.arr + other.arr)

    class _FakeModel:
        def __init__(self) -> None:
            self._p = {
                "vlm.frozen": _FakeParam(np.array([9.0, 9.0])),
                "time_mlp.w": _FakeParam(np.array([1.0, 2.0])),
                "expert.attn.w": _FakeParam(np.array([3.0, 4.0])),
            }

        def named_parameters(self):
            return list(self._p.items())

    fm = _FakeModel()
    sft_act = {"time_mlp.w": _FakeParam(np.array([1.0, 2.0])), "expert.attn.w": _FakeParam(np.array([3.0, 4.0]))}
    d_tm = {"time_mlp.w": _FakeParam(np.array([0.5, -0.5]))}
    n_app = apply_active_graft_inplace(fm, sft_act, d_tm, "float32")
    assert n_app == 1
    assert np.allclose(fm._p["time_mlp.w"].arr, [1.5, 1.5])
    assert np.allclose(fm._p["expert.attn.w"].arr, [3.0, 4.0])
    assert np.allclose(fm._p["vlm.frozen"].arr, [9.0, 9.0])
    # Restore to SFT (empty delta)
    apply_active_graft_inplace(fm, sft_act, {}, "float32")
    assert np.allclose(fm._p["time_mlp.w"].arr, [1.0, 2.0])
    print("  [PASS U6] Streaming active-only graft round-trip & frozen-VLM isolation verified.")
    print("[W2-07 STEP 1 GATE-W1 UNIT TEST] ALL 6/6 PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="W2-07 Step 1 Gate W1: Anti-Timeout-Mirage Eval at max_steps=200 (Strict FP32)")
    ap.add_argument("--unit_test", action="store_true")
    ap.add_argument("--stream_audit_only", action="store_true")
    ap.add_argument("--sft_dir", type=str, default=SFT_DEFAULT)
    ap.add_argument("--sde_dir", type=str, default=SDE_DEFAULT)
    ap.add_argument("--noise_dir", type=str, default=NOISE_DEFAULT)
    ap.add_argument("--ttable_pt", type=str, default=TTABLE_PT_DEFAULT)
    ap.add_argument("--tokenizer_path", type=str, default=TOKENIZER_DEFAULT)
    ap.add_argument("--mw_config_json", type=str, default=str(SCRIPT_DIR / "metaworld_config.json"))
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--replan_steps", type=int, default=5)
    ap.add_argument("--num_steps", type=int, default=5)
    ap.add_argument("--trials_per_task", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--out_json",
        type=str,
        default="/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/results/w207_step1_gateW1_maxsteps200.json",
    )
    args = ap.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    if args.stream_audit_only:
        from run_p90_mw_rl_anatomy_pilot import _classify_key

        t_sa = time.perf_counter()
        _, _, _, _, delta_audit = stream_extract_nonzero_deltas(
            pathlib.Path(args.sft_dir),
            pathlib.Path(args.sde_dir),
            classify_fn=_classify_key,
        )
        assert delta_audit["vlm_attn_mlp_max_abs_diff"] == 0.0
        assert delta_audit["n_timemod_keys"] > 0 and delta_audit["n_anti_timemod_keys"] > 0
        delta_audit["elapsed_s"] = round(time.perf_counter() - t_sa, 2)
        print(f"[W2-07 STREAM AUDIT ONLY PASS] {json.dumps(delta_audit)}", flush=True)
        return

    import torch
    from run_p90_mw_rl_anatomy_pilot import (
        RLinfPi05MetaWorldFP32Engine,
        _classify_key,
        _make_mw_env,
        _reset_mw_crn,
    )
    from run_p92b_single_gpu_ttable_rl import (
        TrainableTTableAdapter,
        _infer_batch_ode,
        _resize224,
        eval_blind_suite,
    )

    t0_all = time.perf_counter()
    out_path = pathlib.Path(args.out_json)
    mw_cfg = json.loads(pathlib.Path(args.mw_config_json).read_text(encoding="utf-8"))
    task_descriptions: Dict[str, str] = mw_cfg["TASK_DESCRIPTIONS"]
    difficulty_to_tasks: Dict[str, List[str]] = mw_cfg["DIFFICULTY_TO_TASKS"]
    all_50_tasks = list(task_descriptions.keys())
    assert len(all_50_tasks) == 50

    ttable_path = pathlib.Path(args.ttable_pt)
    assert ttable_path.exists(), f"Missing trained T-Table checkpoint: {ttable_path}"
    ttable_sha = hashlib.sha256(ttable_path.read_bytes()).hexdigest()

    # SAC P0-OOM Fix: Stream safetensors tensor-by-tensor; retain ONLY non-zero-delta tensors (~1.2 GB vs 14.5 GB)
    sft_active, deltas_sde, sde_timemod_only, sde_anti_timemod, delta_audit = stream_extract_nonzero_deltas(
        pathlib.Path(args.sft_dir),
        pathlib.Path(args.sde_dir),
        classify_fn=_classify_key,
    )
    assert delta_audit["vlm_attn_mlp_max_abs_diff"] == 0.0, (
        f"Unexpected non-zero VLM attn/mlp delta: {delta_audit['vlm_attn_mlp_max_abs_diff']}"
    )
    print(f"[W2-07 GATE-W1 STREAM DELTA AUDIT] {json.dumps(delta_audit)}", flush=True)

    payload: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["experiment"] = "W2-07_STEP1_GATE_W1_MAXSTEPS200"
    payload["config"] = {**vars(args), "dtype": "float32", "ttable_pt_sha256": ttable_sha}
    payload["stream_delta_audit"] = delta_audit
    payload.setdefault("results", {})
    payload.setdefault("comparisons", {})
    payload["status"] = "running"

    torch.cuda.reset_peak_memory_stats()
    gc.collect()
    engine = RLinfPi05MetaWorldFP32Engine(
        ckpt_dir=args.sft_dir,
        tokenizer_path=args.tokenizer_path,
        action_horizon=5,
        num_steps=args.num_steps,
        max_token_len=200,
        norm_mode="quantile",
        device="cuda",
    )
    gc.collect()
    fp32_audit = verify_strict_fp32_module(engine.policy, torch.float32)
    payload["fp32_audit"] = fp32_audit
    print(f"[W2-07 GATE-W1 FP32 AUDIT] {json.dumps(fp32_audit)}", flush=True)

    adapter = TrainableTTableAdapter(engine, num_steps=args.num_steps)
    adapter.eval()

    # G6 Verification 1: Step-0 Bit-Exact Isomorphism (delta_table=0 vs adapter.enabled=False)
    chk_task = all_50_tasks[0]
    env_chk = _make_mw_env(chk_task, make_seed=stable_seed(args.seed, "mw_make", chk_task))
    _ = _reset_mw_crn(env_chk, trial_id=0, ep_seed=stable_seed(args.seed, "mw_reset", chk_task, 0))
    img_chk = _resize224(np.ascontiguousarray(env_chk.render()[::-1, ::-1]))
    env_chk.close()
    adapter.enabled = False
    c_off = _infer_batch_ode(engine, adapter, [img_chk], [task_descriptions[chk_task]], [12345])[0]
    adapter.enabled = True
    c_zero = _infer_batch_ode(engine, adapter, [img_chk], [task_descriptions[chk_task]], [12345])[0]
    iso_diff = float(np.max(np.abs(c_off - c_zero)))
    assert iso_diff == 0.0, f"Step-0 T-Table isomorphism FAILED: max_abs_diff={iso_diff}"

    # G6 Verification 2: Deterministic zero-noise cross-seed invariance across seed=7 vs seed=19 on 2 tasks
    adapter.enabled = False
    det_check_tasks = [all_50_tasks[0], all_50_tasks[10]]
    det_runs: Dict[int, List[Tuple[bool, int]]] = {}
    for s_chk in (7, 19):
        outcomes_s: List[Tuple[bool, int]] = []
        for tname in det_check_tasks:
            e = _make_mw_env(tname, make_seed=stable_seed(7, "mw_make", tname))
            _ = _reset_mw_crn(e, trial_id=0, ep_seed=stable_seed(7, "mw_reset", tname, 0))
            ok_d, st_d = False, 0
            ch_d: Optional[np.ndarray] = None
            ptr_d = 0
            while st_d < 50:
                if ch_d is None or ptr_d >= args.replan_steps:
                    im_d = np.ascontiguousarray(e.render()[::-1, ::-1])
                    # Pass distinct step_seed derived from s_chk, but noise_scale=0.0 -> must be bit-identical!
                    ch_d = engine.infer_chunk(
                        img_hwc=im_d,
                        prompt=task_descriptions[tname],
                        step_seed=stable_seed(s_chk, "det_chk", tname, st_d),
                        noise_scale=0.0,
                        num_steps=args.num_steps,
                    )
                    ptr_d = 0
                _, _, term, trunc, info = e.step(ch_d[ptr_d])
                ptr_d += 1
                st_d += 1
                if bool(info.get("success", 0)):
                    ok_d = True
                    break
                if term or trunc:
                    break
            e.close()
            outcomes_s.append((ok_d, st_d))
        det_runs[s_chk] = outcomes_s
    det_invariant = det_runs[7] == det_runs[19]
    assert det_invariant, f"G6 deterministic cross-seed invariance FAILED: seed7={det_runs[7]} vs seed19={det_runs[19]}"
    payload["preflight"] = {
        "step0_ttable_isomorphism_max_diff": iso_diff,
        "deterministic_seed_invariance_verified": det_invariant,
        "deterministic_check_outcomes": {"seed_7": det_runs[7], "seed_19": det_runs[19]},
        "passed": True,
    }
    atomic_write_json(out_path, payload)
    print(f"[W2-07 GATE-W1 PREFLIGHT PASS] iso_diff={iso_diff}, det_invariant={det_invariant}", flush=True)

    trial_ids = list(range(args.trials_per_task))
    eval_plan = [
        ("sft", {}, False),
        ("flowsde_full", deltas_sde, False),
        ("sde_timemod_only", sde_timemod_only, False),
        ("sde_anti_timemod", sde_anti_timemod, False),
        ("p92b_ttable_iter45", {}, True),
    ]

    for mname, delta_dict, use_ttable in eval_plan:
        if mname in payload["results"] and payload["results"][mname].get("n_total") == 50 * args.trials_per_task:
            print(
                f"  [SKIP CACHED] {mname}: SR@200={payload['results'][mname]['pooled_sr_pct']}% "
                f"(virtual<=100={payload['results'][mname]['virtual_le100_sr_pct']}%)",
                flush=True,
            )
            continue

        with torch.no_grad():
            apply_active_graft_inplace(engine.model, sft_active, delta_dict, torch.float32)
        if use_ttable:
            sd_tt = torch.load(str(ttable_path), map_location=engine.device, weights_only=True)
            adapter.load_state_dict(sd_tt, strict=True)
            for p in adapter.parameters():
                assert p.dtype == torch.float32
            adapter.enabled = True
        else:
            adapter.enabled = False

        t_m = time.perf_counter()
        raw_res = eval_blind_suite(
            engine=engine,
            adapter=adapter,
            task_list=all_50_tasks,
            trial_ids=trial_ids,
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
            label=f"{mname}@200",
        )
        sm = summarize_arm_episodes(
            method_name=mname,
            episodes=raw_res["episodes"],
            difficulty_to_tasks=difficulty_to_tasks,
            max_steps=args.max_steps,
            elapsed_s=time.perf_counter() - t_m,
        )
        payload["results"][mname] = sm
        print(
            f"  [SUMMARY {mname:18s}] SR@200={sm['pooled_sr_pct']:5.1f}% | virtual<=100={sm['virtual_le100_sr_pct']:5.1f}% "
            f"(+{sm['rescued_in_101_200_count']} in 101..200) | timeout_fail={sm['timeout_failure_count']}/{sm['n_fail']} "
            f"({sm['timeout_failure_frac_pct']}%) | mean_succ_steps={sm['mean_success_steps']}",
            flush=True,
        )
        atomic_write_json(out_path, payload)

    adapter.remove()

    # Paired comparisons with 50-task clustered bootstrap 95% CIs + exact McNemar
    res = payload["results"]
    pairs = [
        ("flowsde_full_vs_sft", "flowsde_full", "sft"),
        ("sde_timemod_only_vs_sft", "sde_timemod_only", "sft"),
        ("sde_anti_timemod_vs_sft", "sde_anti_timemod", "sft"),
        ("p92b_ttable_iter45_vs_sft", "p92b_ttable_iter45", "sft"),
        ("sde_timemod_only_vs_flowsde_full", "sde_timemod_only", "flowsde_full"),
        ("p92b_ttable_iter45_vs_flowsde_full", "p92b_ttable_iter45", "flowsde_full"),
    ]
    for pname, a_key, b_key in pairs:
        payload["comparisons"][pname] = task_clustered_bootstrap_ci(res[a_key]["episodes"], res[b_key]["episodes"])

    payload["gate_w1"] = evaluate_gate_w1(res)
    payload["vram_audit"] = {
        "max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1),
        "max_memory_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024.0 ** 2), 1),
    }
    payload["total_elapsed_s"] = round(time.perf_counter() - t0_all, 2)
    payload["status"] = "completed"
    atomic_write_json(out_path, payload)

    print("=== [W2-07 GATE W1 FINAL VERDICT] ===", json.dumps(payload["gate_w1"], indent=2), flush=True)
    print("=== [W2-07 GATE W1 VRAM AUDIT] ===", json.dumps(payload["vram_audit"]), flush=True)


if __name__ == "__main__":
    main()
