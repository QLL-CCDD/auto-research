#!/usr/bin/env python3
"""
Wave 2 Pilot P101 — W2-10 (GHOST-FLOW):
Ghost Dimensions in Cross-Embodiment Flow-VLAs: Input-Gradient Hijacking,
Post-RL Variance Inversion, and the Gaussian-Annulus Collapse Paradox
=========================================================================
Strict torch.float32, zero-privilege, zero-RoboDojo, paired-CRN closed-loop causal
evaluation on official MetaWorld MT50 across TWO independent architectures & TWO RL
algorithms already on disk (zero downloads):
  - Primary   : RLinf-Pi05-MetaWorld-RL-FlowNoise (3.6B, 37x adaRMS, strongest 61.8% ghost variance)
  - Cross-Algo: RLinf-Pi05-MetaWorld-RL-FlowSDE   (3.6B, 37x adaRMS, 49.0% ghost variance)
  - Cross-Arch: RLinf-Pi0-MetaWorld-RL-FlowSDE    (3.3B, no adaRMS, weak 2nd-order shell curvature)

SAC Forensic Redlines (100% enforced in code):
  1. Zero-Selection Fixed 4x4 Stratified Gate A (16 tasks x 2 trials = n=32 paired CRN):
     Uses first 4 tasks of each official MetaWorld difficulty tier (easy/medium/hard/very_hard).
  2. Closed-Loop Ghost Flip Rate (4 ghost seeds, identical env CRN + identical active noise z_act):
     Quantifies how often resampling ONLY the 28 unused padded dimensions flips closed-loop
     episode success/failure (`0 < sum(succ_4) < 4`). Slot 0 is bit-exact with `default_single_k5`.
  3. 10-Arm Head-to-Head Closed-Loop Veto-1 / Veto-7 Showdown + Real CUDA `ms/chunk` Timing:
     - 1x arms : `default_single_k5`, `veto1_zeropad_k5`, `veto1_zeroall_k5`,
                 `veto1_zeroall_k2` (explicit boundary check vs sealed VLA-06 K2_zero),
                 `veto1_equi_single_k5` (1.00x deterministic unit-shell template in {-1,+1}^(H x 28)),
                 `veto1_default_k10` (Veto-7 equal-NFE single-trajectory K=10 control: 1x VLM + 10 Expert NFE)
     - 2x KV-shared batch=2 arms (single VLM prefill, batch=2 x K=5 = 10 Expert NFE):
                 `veto1_indep2_k5`, `veto1_full_anti2_k5`,
                 `ours_equi_anti2_k5` (zero-randomness deterministic antithetic shell pair),
                 `ours_ghost_anti2_k5` (on-shell antithetic ghost pair preserving z_act)
  4. Hard 15-Minute Veto-5 / Veto-1 / Veto-7 Gate-A Fuse (Closed-Loop SR Only, Zero Tie Loopholes):
     Requires BOTH `best_ours - default_single >= +6.25 pp` (>= +2/32 net wins) AND
     `best_ours > max(all 7 Veto-1/Veto-7 baselines)` (strictly beats every 1x/2x/K=10 baseline).
     Otherwise immediately exits with `EARLY_STOP_GATE_A_CLOSED_LOOP_ABSORBED` and releases GPU.
     On Gate-A PASS, Full Part 1 reuses the exact 16-task Gate-A results and evaluates only the
     remaining 34 tasks (lossless bit-exact merge into MT50 n=100) before cross-algo & cross-arch.
  5. Strict FP32, Zero-Backbone-Drift Checksum, Bit-Exact CRN Assertion, Batch=2 KV-Shared
     Equivalence Assertion (<1e-4 vs 2x batch=1), Atomic BOM-Free LF UTF-8 JSON, `--unit_test`.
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

try:
    import torch
except ImportError:  # pragma: no cover - local CPU unit_test fallback
    torch = None  # type: ignore[assignment]


def _no_grad():
    if torch is not None:
        return torch.no_grad()
    return lambda fn: fn

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent


def _resolve_w207_dir() -> pathlib.Path:
    for cand in (
        SCRIPT_DIR.parent / "w207_rl_anatomy",
        SCRIPT_DIR.parent / "exp_w207_rl_anatomy",
        pathlib.Path("/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy"),
    ):
        if cand.exists():
            return cand
    return SCRIPT_DIR.parent / "w207_rl_anatomy"


W207_DIR = _resolve_w207_dir()

PI05_NOISE_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi05_mw_flownoise"
PI05_SDE_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi05_mw_flowsde"
PI0_SDE_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi0_mw_flowsde"
TOKENIZER_DEFAULT = "/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model"
OUT_JSON_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w210_ghost_flow/results/p101_w210_ghost_flow_pilot.json"

ALL_10_ARMS: Tuple[str, ...] = (
    "default_single_k5",
    "veto1_zeropad_k5",
    "veto1_zeroall_k5",
    "veto1_zeroall_k2",
    "veto1_equi_single_k5",
    "veto1_default_k10",
    "veto1_indep2_k5",
    "veto1_full_anti2_k5",
    "ours_equi_anti2_k5",
    "ours_ghost_anti2_k5",
)

VETO1_ARMS: Tuple[str, ...] = (
    "veto1_zeropad_k5",
    "veto1_zeroall_k5",
    "veto1_zeroall_k2",
    "veto1_equi_single_k5",
    "veto1_default_k10",
    "veto1_indep2_k5",
    "veto1_full_anti2_k5",
)

PI05_SDE_ARMS: Tuple[str, ...] = (
    "default_single_k5",
    "veto1_zeropad_k5",
    "veto1_zeroall_k5",
    "veto1_zeroall_k2",
    "veto1_equi_single_k5",
    "ours_equi_anti2_k5",
    "ours_ghost_anti2_k5",
)

PI0_SDE_ARMS: Tuple[str, ...] = (
    "default_single_k5",
    "veto1_zeropad_k5",
    "veto1_zeroall_k5",
    "veto1_equi_single_k5",
    "ours_equi_anti2_k5",
    "ours_ghost_anti2_k5",
)

GHOST_FLIP_EXTRA_ARMS: Tuple[str, ...] = (
    "ghost_flip_slot1",
    "ghost_flip_slot2",
    "ghost_flip_slot3",
)


# =============================================================================
# Core Pure-Math / Deterministic Primitives (Zero External Sim Dependencies)
# =============================================================================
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


def paired_compare(res_a: Dict[str, Any], res_b: Dict[str, Any]) -> Dict[str, Any]:
    eps_a = {e["ep_key"]: bool(e["success"]) for e in res_a["episodes"]}
    eps_b = {e["ep_key"]: bool(e["success"]) for e in res_b["episodes"]}
    keys = sorted(set(eps_a.keys()) & set(eps_b.keys()))
    assert len(keys) == len(eps_a) == len(eps_b) and len(keys) > 0, "Paired episode key mismatch!"
    w = sum(1 for k in keys if eps_a[k] and not eps_b[k])
    l = sum(1 for k in keys if (not eps_a[k]) and eps_b[k])
    both_ok = sum(1 for k in keys if eps_a[k] and eps_b[k])
    both_fail = sum(1 for k in keys if (not eps_a[k]) and (not eps_b[k]))
    diff_pp = round(100.0 * (w - l) / float(len(keys)), 2)
    return {
        "n_pairs": len(keys),
        "wins": w,
        "losses": l,
        "both_success": both_ok,
        "both_fail": both_fail,
        "diff_pp": diff_pp,
        "mcnemar_p": round(exact_mcnemar_two_sided(w, l), 6),
    }


def atomic_write_json(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=2) + "\n"
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def build_equi_shell_pad_np(horizon: int, d_pad: int) -> np.ndarray:
    """
    Deterministic zero-mean, unit-variance, exact-shell-radius (sqrt(d_pad) per token)
    binary antipodal tensor in {-1, +1}^(1, horizon, d_pad).
    Requires even d_pad (true for 32 - 4 = 28 and 32 - 14 = 18; for odd d_pad uses centered orthogonal norm).
    """
    arr = np.ones((1, horizon, d_pad), dtype=np.float32)
    for h in range(horizon):
        for j in range(d_pad):
            arr[0, h, j] = 1.0 if ((h + j) % 2 == 0) else -1.0
    if d_pad % 2 == 1:
        arr = arr - arr.mean(axis=-1, keepdims=True)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        arr = arr / np.maximum(norms, 1e-8) * math.sqrt(float(d_pad))
    return arr.astype(np.float32)


def build_arm_init_noise(
    arm_name: str,
    step_seed: int,
    horizon: int,
    max_action_dim: int,
    d_act: int,
    device: Any,
) -> Tuple[Any, int, int]:
    """
    Constructs exact CRN initial noise tensor `x_init` of shape (B, horizon, max_action_dim),
    returning `(x_init, batch_size, k_steps)`.
    CRITICAL CRN INVARIANT:
      - `default_single_k5` uses exact `torch.randn((1, H, 32), generator=seed(step_seed))`
        matching P90/P91 bit-for-bit.
      - All ghost-ablation / ghost-antithetic arms preserve the EXACT same `x[:, :, :d_act]`
        as `default_single_k5` for the same `step_seed`.
    """
    assert torch is not None
    d_pad = max_action_dim - d_act
    g0 = torch.Generator(device=device).manual_seed(int(step_seed))
    x0 = torch.randn((1, horizon, max_action_dim), generator=g0, device=device, dtype=torch.float32)

    if arm_name == "default_single_k5":
        return x0, 1, 5

    if arm_name in GHOST_FLIP_EXTRA_ARMS:
        slot = int(arm_name[-1])
        gp = torch.Generator(device=device).manual_seed(stable_seed(step_seed, "ghost_slot", slot))
        xp = torch.randn((1, horizon, max_action_dim), generator=gp, device=device, dtype=torch.float32)
        x = x0.clone()
        x[:, :, d_act:] = xp[:, :, d_act:]
        return x, 1, 5

    if arm_name == "veto1_zeropad_k5":
        x = x0.clone()
        x[:, :, d_act:] = 0.0
        return x, 1, 5

    if arm_name == "veto1_zeroall_k5":
        return torch.zeros((1, horizon, max_action_dim), device=device, dtype=torch.float32), 1, 5

    if arm_name == "veto1_zeroall_k2":
        return torch.zeros((1, horizon, max_action_dim), device=device, dtype=torch.float32), 1, 2

    if arm_name == "veto1_equi_single_k5":
        equi = torch.from_numpy(build_equi_shell_pad_np(horizon, d_pad)).to(device=device, dtype=torch.float32)
        x = x0.clone()
        x[:, :, d_act:] = equi
        return x, 1, 5

    if arm_name == "veto1_default_k10":
        return x0, 1, 10

    if arm_name == "veto1_indep2_k5":
        g1 = torch.Generator(device=device).manual_seed(stable_seed(step_seed, "indep2_second"))
        x1 = torch.randn((1, horizon, max_action_dim), generator=g1, device=device, dtype=torch.float32)
        return torch.cat([x0, x1], dim=0), 2, 5

    if arm_name == "veto1_full_anti2_k5":
        return torch.cat([x0, -x0], dim=0), 2, 5

    if arm_name == "ours_equi_anti2_k5":
        equi = torch.from_numpy(build_equi_shell_pad_np(horizon, d_pad)).to(device=device, dtype=torch.float32)
        xp = x0.clone()
        xp[:, :, d_act:] = equi
        xn = x0.clone()
        xn[:, :, d_act:] = -equi
        return torch.cat([xp, xn], dim=0), 2, 5

    if arm_name == "ours_ghost_anti2_k5":
        xn = x0.clone()
        xn[:, :, d_act:] = -x0[:, :, d_act:]
        return torch.cat([x0, xn], dim=0), 2, 5

    raise ValueError(f"Unknown arm_name: {arm_name}")


def compute_ghost_flip_summary(slot_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    assert len(slot_results) == 4, f"Expected 4 ghost slots, got {len(slot_results)}"
    ep_maps = [{e["ep_key"]: bool(e["success"]) for e in r["episodes"]} for r in slot_results]
    keys = sorted(ep_maps[0].keys())
    for m in ep_maps[1:]:
        assert sorted(m.keys()) == keys, "Episode key mismatch across ghost flip slots!"

    flip_keys: List[str] = []
    always_ok = 0
    always_fail = 0
    for k in keys:
        cnt = sum(int(m[k]) for m in ep_maps)
        if cnt == 4:
            always_ok += 1
        elif cnt == 0:
            always_fail += 1
        else:
            flip_keys.append(k)

    slot_srs = [float(r["pooled_sr_pct"]) for r in slot_results]
    flip_rate = round(100.0 * len(flip_keys) / max(1, len(keys)), 2)
    return {
        "n_episodes": len(keys),
        "n_slots": 4,
        "n_flipped": len(flip_keys),
        "n_always_success": always_ok,
        "n_always_fail": always_fail,
        "ghost_flip_rate_pct": flip_rate,
        "slot_sr_pct": slot_srs,
        "slot_sr_min_pct": round(float(min(slot_srs)), 2),
        "slot_sr_max_pct": round(float(max(slot_srs)), 2),
        "slot_sr_mean_pct": round(float(np.mean(slot_srs)), 2),
        "slot_sr_std_pct": round(float(np.std(slot_srs)), 2),
        "flipped_ep_keys": flip_keys,
    }


def evaluate_gate_a_verdict(
    gate_a_results: Dict[str, Dict[str, Any]],
    flip_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    SAC Redline 4 (Veto 5 + Veto 1 + Veto 7 — Closed-Loop SR Only, Zero Tie Loopholes):
      Strictly requires BOTH:
        1. best_ours - default_single >= +6.25 pp (at least +2/32 net wins on fixed 4x4 n=32 CRN)
        2. best_ours > max(all 7 Veto-1 / Veto-7 1x / 2x / K=10 baselines) (strict beat, no ties!)
      Diagnostic flag `diag_high_flip_and_zeropad_collapse` is logged for forensics only and
      NEVER relaxes the pass gate. Otherwise immediately triggers EARLY_STOP_GATE_A_CLOSED_LOOP_ABSORBED.
    """
    sr_def = float(gate_a_results["default_single_k5"]["pooled_sr_pct"])
    sr_zp = float(gate_a_results["veto1_zeropad_k5"]["pooled_sr_pct"])
    sr_za5 = float(gate_a_results["veto1_zeroall_k5"]["pooled_sr_pct"])
    sr_za2 = float(gate_a_results["veto1_zeroall_k2"]["pooled_sr_pct"])
    sr_eq1 = float(gate_a_results["veto1_equi_single_k5"]["pooled_sr_pct"])
    sr_k10 = float(gate_a_results["veto1_default_k10"]["pooled_sr_pct"])
    sr_ind2 = float(gate_a_results["veto1_indep2_k5"]["pooled_sr_pct"])
    sr_fa2 = float(gate_a_results["veto1_full_anti2_k5"]["pooled_sr_pct"])
    sr_eq2 = float(gate_a_results["ours_equi_anti2_k5"]["pooled_sr_pct"])
    sr_gh2 = float(gate_a_results["ours_ghost_anti2_k5"]["pooled_sr_pct"])

    best_ours = max(sr_eq2, sr_gh2)
    best_ours_arm = "ours_equi_anti2_k5" if sr_eq2 >= sr_gh2 else "ours_ghost_anti2_k5"
    veto1_map = {k: float(gate_a_results[k]["pooled_sr_pct"]) for k in VETO1_ARMS}
    best_veto1_arm = max(veto1_map.items(), key=lambda kv: kv[1])[0]
    best_veto1 = veto1_map[best_veto1_arm]
    flip_pct = float(flip_summary["ghost_flip_rate_pct"])

    beats_default_625 = (best_ours - sr_def) >= (6.25 - 1e-6)
    strictly_beats_all_veto1 = best_ours > (best_veto1 + 1e-6)
    overall_pass = bool(beats_default_625 and strictly_beats_all_veto1)
    diag_flip_and_collapse = bool((flip_pct >= 10.0 - 1e-6) and ((sr_def - sr_zp) >= 12.5 - 1e-6))

    return {
        "beats_default_ge_625pp": bool(beats_default_625),
        "strictly_beats_all_veto1": bool(strictly_beats_all_veto1),
        "diag_high_flip_and_zeropad_collapse": diag_flip_and_collapse,
        "overall_pass": overall_pass,
        "decision": "PASS_SCALE_TO_FULL_MT50" if overall_pass else "EARLY_STOP_GATE_A_CLOSED_LOOP_ABSORBED",
        "best_ours_arm": best_ours_arm,
        "best_ours_sr_pct": best_ours,
        "best_veto1_arm": best_veto1_arm,
        "best_veto1_sr_pct": best_veto1,
        "gain_vs_default_pp": round(best_ours - sr_def, 2),
        "gain_vs_best_veto1_pp": round(best_ours - best_veto1, 2),
        "zeropad_drop_vs_default_pp": round(sr_def - sr_zp, 2),
        "ghost_flip_rate_pct": flip_pct,
        "all_arm_sr_pct": {
            "default_single_k5": sr_def,
            "veto1_zeropad_k5": sr_zp,
            "veto1_zeroall_k5": sr_za5,
            "veto1_zeroall_k2": sr_za2,
            "veto1_equi_single_k5": sr_eq1,
            "veto1_default_k10": sr_k10,
            "veto1_indep2_k5": sr_ind2,
            "veto1_full_anti2_k5": sr_fa2,
            "ours_equi_anti2_k5": sr_eq2,
            "ours_ghost_anti2_k5": sr_gh2,
        },
    }


def select_stratified_16_tasks(difficulty_to_tasks: Dict[str, List[str]]) -> List[str]:
    """Fixed 4x4 stratified MetaWorld panel (zero cherry-picking)."""
    tasks = (
        list(difficulty_to_tasks["easy"][:4])
        + list(difficulty_to_tasks["medium"][:4])
        + list(difficulty_to_tasks["hard"][:4])
        + list(difficulty_to_tasks["very_hard"][:4])
    )
    assert len(tasks) == 16 and len(set(tasks)) == 16, f"Invalid 4x4 stratified tasks: {len(tasks)}"
    return tasks


# =============================================================================
# Batch=2 KV-Shared Inference Engine Wrapper (Supports Both Pi0.5 & Pi0)
# =============================================================================
def _expand_pkv_batch(pkv: Any, batch_size: int) -> Any:
    if batch_size == 1:
        return pkv
    from transformers.cache_utils import DynamicCache

    new_cache = DynamicCache()
    if hasattr(pkv, "layers") and len(pkv.layers) > 0:
        for li, lyr in enumerate(pkv.layers):
            k = lyr.keys.repeat(batch_size, 1, 1, 1).contiguous()
            v = lyr.values.repeat(batch_size, 1, 1, 1).contiguous()
            new_cache.update(k, v, li)
        return new_cache
    if hasattr(pkv, "key_cache"):
        for li in range(len(pkv.key_cache)):
            k = pkv.key_cache[li].repeat(batch_size, 1, 1, 1).contiguous()
            v = pkv.value_cache[li].repeat(batch_size, 1, 1, 1).contiguous()
            new_cache.update(k, v, li)
        return new_cache
    return tuple(
        (k.repeat(batch_size, 1, 1, 1).contiguous(), v.repeat(batch_size, 1, 1, 1).contiguous())
        for (k, v) in pkv
    )


def _pkv_seq_len(pkv: Any) -> int:
    if hasattr(pkv, "layers") and len(pkv.layers) > 0:
        return int(pkv.layers[0].keys.shape[-2])
    if hasattr(pkv, "key_cache") and len(pkv.key_cache) > 0:
        return int(pkv.key_cache[0].shape[-2])
    return int(pkv[0][0].shape[-2])


def _backbone_checksum(model: Any) -> str:
    h = hashlib.sha256()
    for k, p in sorted(model.named_parameters()):
        assert p.dtype == torch.float32, f"Non-FP32 parameter detected: {k} ({p.dtype})"
        h.update(f"{k}:{float(p.data.sum().item()):.8e}:{float(p.data.norm().item()):.8e}|".encode("utf-8"))
    return h.hexdigest()


@_no_grad()
def _prefill_vlm(
    engine: Any,
    img_hwc: np.ndarray,
    prompt: str,
) -> Tuple[Any, Any]:
    import cv2
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, prepare_attention_masks_4d

    rsz = engine.resize_size
    img = cv2.resize(img_hwc, (rsz, rsz), interpolation=cv2.INTER_LINEAR)
    t_img = (
        torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).to(engine.device, dtype=torch.float32)
        / 255.0
        * 2.0
        - 1.0
    )
    t_pad = torch.ones_like(t_img) * -1.0
    images = [t_img, t_pad, t_pad]
    img_masks = [
        torch.ones(1, dtype=torch.bool, device=engine.device),
        torch.zeros(1, dtype=torch.bool, device=engine.device),
        torch.zeros(1, dtype=torch.bool, device=engine.device),
    ]
    lang_tokens, lang_masks = engine._tokenize_openpi(prompt)
    prefix_embs, prefix_pad_masks, prefix_att_masks = engine.model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    att4d = prepare_attention_masks_4d(att2d)
    engine.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = engine.model.paligemma_with_expert.forward(
        attention_mask=att4d,
        position_ids=pos_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )
    return prefix_pad_masks, pkv


@_no_grad()
def _denoise_batched(
    engine: Any,
    arch: str,
    prefix_pad_masks: Any,
    pkv: Any,
    x_init: Any,
    k_steps: int,
    state_vec: np.ndarray,
) -> Any:
    bsz = int(x_init.shape[0])
    pm = prefix_pad_masks if bsz == 1 else prefix_pad_masks.repeat(bsz, 1).contiguous()
    pkv_use = _expand_pkv_batch(pkv, bsz)
    state_32 = None
    if arch == "pi0":
        s1 = engine._encode_state(state_vec)
        state_32 = s1 if bsz == 1 else s1.repeat(bsz, 1).contiguous()

    x = x_init.clone()
    dt = -1.0 / float(k_steps)
    for step in range(k_steps):
        t_tensor = torch.full((bsz,), 1.0 + step * dt, dtype=torch.float32, device=engine.device)
        if arch == "pi05":
            v = engine.model.denoise_step(prefix_pad_masks=pm, past_key_values=pkv_use, x_t=x, timestep=t_tensor)
        else:
            v = engine.model.denoise_step(state=state_32, prefix_pad_masks=pm, past_key_values=pkv_use, x_t=x, timestep=t_tensor)
        x = x + dt * v
    return x


@_no_grad()
def _unnormalize_action(engine: Any, x_final: Any) -> np.ndarray:
    # Average across batch dim (bsz=1 is identity; bsz=2 is exact antithetic/indep average;
    # quantile and mean_std unnormalization are strictly affine, so pre/post-unnorm averaging are algebraically identical).
    sliced = x_final[:, :, : engine.action_dim].mean(dim=0, keepdim=True)
    if engine.norm_mode == "quantile":
        unnorm = (sliced + 1.0) / 2.0 * (engine._act_q99 - engine._act_q01 + 1e-6) + engine._act_q01
    elif engine.norm_mode == "mean_std":
        unnorm = sliced * (engine._act_std + 1e-6) + engine._act_mean
    else:
        raise ValueError(f"Unsupported norm_mode: {engine.norm_mode}")
    return unnorm[0].detach().cpu().numpy().astype(np.float32)


@_no_grad()
def infer_chunk_with_arm(
    engine: Any,
    arch: str,
    arm_name: str,
    img_hwc: np.ndarray,
    state_vec: np.ndarray,
    prompt: str,
    step_seed: int,
) -> Tuple[np.ndarray, float]:
    use_cuda_timing = torch.cuda.is_available() and (engine.device.type == "cuda")
    if use_cuda_timing:
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
    else:
        t0 = time.perf_counter()

    prefix_pad_masks, pkv = _prefill_vlm(engine, img_hwc=img_hwc, prompt=prompt)
    x_init, _bsz, k_steps = build_arm_init_noise(
        arm_name=arm_name,
        step_seed=step_seed,
        horizon=engine.action_horizon,
        max_action_dim=engine.max_action_dim,
        d_act=engine.action_dim,
        device=engine.device,
    )
    x_final = _denoise_batched(
        engine=engine,
        arch=arch,
        prefix_pad_masks=prefix_pad_masks,
        pkv=pkv,
        x_init=x_init,
        k_steps=k_steps,
        state_vec=state_vec,
    )
    chunk = _unnormalize_action(engine, x_final)

    if use_cuda_timing:
        ev_end.record()
        torch.cuda.synchronize(engine.device)
        ms = float(ev_start.elapsed_time(ev_end))
    else:
        ms = (time.perf_counter() - t0) * 1000.0
    return chunk, ms


@_no_grad()
def assert_batch2_kv_equivalence(engine: Any, arch: str) -> Dict[str, Any]:
    """
    Hard runtime verification that batch=2 KV-shared Action Expert denoising matches
    two independent batch=1 calls to <1e-4 max_abs_diff and never mutates the cached VLM pkv.
    """
    g_img = torch.Generator(device="cpu").manual_seed(2026)
    dummy_img = (torch.rand((224, 224, 3), generator=g_img, dtype=torch.float32).numpy() * 255.0).astype(np.uint8)
    dummy_state = np.array([0.1, -0.2, 0.3, 0.0], dtype=np.float32)
    pm, pkv = _prefill_vlm(engine, img_hwc=dummy_img, prompt="pick up the red block")
    seq_before = _pkv_seq_len(pkv)

    x_pair, bsz, k_steps = build_arm_init_noise(
        arm_name="ours_ghost_anti2_k5",
        step_seed=777,
        horizon=engine.action_horizon,
        max_action_dim=engine.max_action_dim,
        d_act=engine.action_dim,
        device=engine.device,
    )
    assert bsz == 2 and k_steps == 5
    out_b2 = _denoise_batched(engine, arch, pm, pkv, x_pair, k_steps, dummy_state)
    out_s0 = _denoise_batched(engine, arch, pm, pkv, x_pair[0:1], k_steps, dummy_state)
    out_s1 = _denoise_batched(engine, arch, pm, pkv, x_pair[1:2], k_steps, dummy_state)
    seq_after = _pkv_seq_len(pkv)

    diff0 = float((out_b2[0:1] - out_s0).abs().max().item())
    diff1 = float((out_b2[1:2] - out_s1).abs().max().item())
    max_diff = max(diff0, diff1)
    assert seq_before == seq_after, f"KV cache mutated during denoise: {seq_before} -> {seq_after}"
    assert max_diff < 1e-4, f"Batch=2 KV-shared equivalence FAILED on {arch}: max_diff={max_diff:.6e}"
    print(
        f"  [BATCH=2 KV-SHARED EQUIV CHECK | {arch}] PASS (max_abs_diff={max_diff:.2e}, pkv_seq={seq_before})",
        flush=True,
    )
    return {"arch": arch, "max_abs_diff": max_diff, "pkv_seq_len": seq_before, "pass": True}


# =============================================================================
# Closed-Loop Paired CRN Evaluation Loop
# =============================================================================
def summarize_eval_episodes(
    arch: str,
    arm_name: str,
    episodes: List[Dict[str, Any]],
    chunk_ms_list: List[float],
    elapsed_s: float,
    difficulty_to_tasks: Dict[str, List[str]],
    keep_chunk_ms: bool = False,
) -> Dict[str, Any]:
    n_ok = sum(1 for e in episodes if e["success"])
    n_tot = len(episodes)
    pooled_sr = 100.0 * n_ok / max(1, n_tot)
    per_task: Dict[str, List[int]] = {}
    for e in episodes:
        per_task.setdefault(e["env_name"], []).append(int(e["success"]))
    per_task_sr = {k: 100.0 * sum(v) / len(v) for k, v in per_task.items()}
    tier_srs: Dict[str, float] = {}
    for tier, tnames in difficulty_to_tasks.items():
        vals = [per_task_sr[t] for t in tnames if t in per_task_sr]
        if vals:
            tier_srs[tier] = round(float(np.mean(vals)), 2)
    macro_sr = round(float(np.mean(list(tier_srs.values()))), 2) if tier_srs else round(pooled_sr, 2)
    mean_ms = round(float(np.mean(chunk_ms_list)), 3) if chunk_ms_list else 0.0
    p50_ms = round(float(np.percentile(chunk_ms_list, 50)), 3) if chunk_ms_list else 0.0
    p95_ms = round(float(np.percentile(chunk_ms_list, 95)), 3) if chunk_ms_list else 0.0
    res: Dict[str, Any] = {
        "arch": arch,
        "method": arm_name,
        "n_success": n_ok,
        "n_total": n_tot,
        "pooled_sr_pct": round(pooled_sr, 2),
        "macro4_sr_pct": macro_sr,
        "tier_sr_pct": tier_srs,
        "latency_ms_per_chunk": {
            "mean": mean_ms,
            "p50": p50_ms,
            "p95": p95_ms,
            "n_chunks": len(chunk_ms_list),
        },
        "elapsed_s": round(float(elapsed_s), 2),
        "episodes": episodes,
    }
    if keep_chunk_ms:
        res["chunk_ms_samples"] = [round(float(x), 3) for x in chunk_ms_list]
    return res


def merge_eval_results(
    cached_16: Dict[str, Any],
    remaining_34: Dict[str, Any],
    all_50_tasks: List[str],
    difficulty_to_tasks: Dict[str, List[str]],
) -> Dict[str, Any]:
    """
    Lossless bit-exact merge of Gate-A 16-task CRN results with remaining 34-task CRN results
    into the canonical all_50_tasks order (saves ~15 min GPU on Full Part 1 with zero bias).
    """
    assert cached_16["arch"] == remaining_34["arch"], "Arch mismatch during merge!"
    assert cached_16["method"] == remaining_34["method"], "Method mismatch during merge!"
    tasks_a = {e["env_name"] for e in cached_16["episodes"]}
    tasks_b = {e["env_name"] for e in remaining_34["episodes"]}
    assert tasks_a.isdisjoint(tasks_b), f"Overlapping tasks during merge: {tasks_a & tasks_b}"
    assert (tasks_a | tasks_b) == set(all_50_tasks), "Merged task set does not match all_50_tasks!"

    order_map = {t: i for i, t in enumerate(all_50_tasks)}
    merged_eps = list(cached_16["episodes"]) + list(remaining_34["episodes"])
    merged_eps.sort(key=lambda e: (order_map[e["env_name"]], int(e["trial_id"])))

    ms_a = list(cached_16.get("chunk_ms_samples", []))
    ms_b = list(remaining_34.get("chunk_ms_samples", []))
    merged_ms = ms_a + ms_b
    merged_elapsed = float(cached_16["elapsed_s"]) + float(remaining_34["elapsed_s"])

    return summarize_eval_episodes(
        arch=cached_16["arch"],
        arm_name=cached_16["method"],
        episodes=merged_eps,
        chunk_ms_list=merged_ms,
        elapsed_s=merged_elapsed,
        difficulty_to_tasks=difficulty_to_tasks,
        keep_chunk_ms=False,
    )


def eval_arm(
    engine: Any,
    arch: str,
    arm_name: str,
    task_list: List[str],
    task_descriptions: Dict[str, str],
    difficulty_to_tasks: Dict[str, List[str]],
    trials_per_task: int,
    max_steps: int,
    replan_steps: int,
    seed: int,
    make_mw_env_fn: Any,
    reset_mw_crn_fn: Any,
    keep_chunk_ms: bool = False,
) -> Dict[str, Any]:
    episodes: List[Dict[str, Any]] = []
    chunk_ms_list: List[float] = []
    t0 = time.perf_counter()

    for env_name in task_list:
        prompt = task_descriptions[env_name]
        mk_seed = stable_seed(seed, "mw_make", env_name)
        env = make_mw_env_fn(env_name, make_seed=mk_seed)
        for trial_id in range(trials_per_task):
            ep_seed = stable_seed(seed, "mw_reset", env_name, trial_id)
            obs = reset_mw_crn_fn(env, trial_id=trial_id, ep_seed=ep_seed)

            success = False
            steps = 0
            chunk: Optional[np.ndarray] = None
            ptr = 0
            replan_idx = 0

            while steps < max_steps:
                if chunk is None or ptr >= replan_steps:
                    img = np.ascontiguousarray(env.render()[::-1, ::-1])
                    step_seed = stable_seed(seed, "flow_noise", env_name, trial_id, replan_idx)
                    chunk, ms = infer_chunk_with_arm(
                        engine=engine,
                        arch=arch,
                        arm_name=arm_name,
                        img_hwc=img,
                        state_vec=np.asarray(obs, dtype=np.float32)[:4],
                        prompt=prompt,
                        step_seed=step_seed,
                    )
                    chunk_ms_list.append(ms)
                    ptr = 0
                    replan_idx += 1

                act = chunk[ptr]
                ptr += 1
                obs, _, terminated, truncated, info = env.step(act)
                steps += 1
                if bool(info.get("success", 0)):
                    success = True
                    break
                if terminated or truncated:
                    break

            episodes.append(
                {
                    "ep_key": f"{env_name}|e{trial_id:02d}",
                    "env_name": env_name,
                    "trial_id": trial_id,
                    "ep_seed": ep_seed,
                    "success": bool(success),
                    "steps": int(steps),
                }
            )
        env.close()

    elapsed = time.perf_counter() - t0
    res = summarize_eval_episodes(
        arch=arch,
        arm_name=arm_name,
        episodes=episodes,
        chunk_ms_list=chunk_ms_list,
        elapsed_s=elapsed,
        difficulty_to_tasks=difficulty_to_tasks,
        keep_chunk_ms=keep_chunk_ms,
    )
    ts = res["tier_sr_pct"]
    lat = res["latency_ms_per_chunk"]
    print(
        f"  [{arch:4s} | {arm_name:22s}] Pooled={res['pooled_sr_pct']:5.1f}% ({res['n_success']:3d}/{res['n_total']}) | "
        f"Macro4={res['macro4_sr_pct']:5.1f}% | E={ts.get('easy', 0):4.1f} M={ts.get('medium', 0):4.1f} "
        f"H={ts.get('hard', 0):4.1f} VH={ts.get('very_hard', 0):4.1f} | "
        f"{lat['mean']:5.1f} ms/chunk (p95={lat['p95']:5.1f}) | {res['elapsed_s']:5.1f}s",
        flush=True,
    )
    return res


def _build_summary_rows(res_dict: Dict[str, Any], arm_order: Tuple[str, ...]) -> List[Dict[str, Any]]:
    base_r = res_dict["default_single_k5"]
    base_ms = float(base_r["latency_ms_per_chunk"]["mean"])
    rows: List[Dict[str, Any]] = []
    for a in arm_order:
        r = res_dict[a]
        ms = float(r["latency_ms_per_chunk"]["mean"])
        rows.append(
            {
                "method": a,
                "pooled_sr_pct": r["pooled_sr_pct"],
                "macro4_sr_pct": r["macro4_sr_pct"],
                "tier_sr_pct": r["tier_sr_pct"],
                "mean_ms_per_chunk": ms,
                "latency_ratio_vs_default": round(ms / max(1e-6, base_ms), 3),
                "vs_default_single": paired_compare(r, base_r),
            }
        )
    return rows


# =============================================================================
# Local Pure-CPU Unit Tests (Zero GPU, Zero l40s-1, Zero MetaWorld Required)
# =============================================================================
def run_local_unit_tests() -> None:
    print("=== [LOCAL CPU --unit_test] W2-10 GHOST-FLOW P101 ===", flush=True)

    # 1. Deterministic Equi-Shell geometry assertions (d_pad=28 even & d_pad=25 odd)
    for d_pad in (28, 25, 18):
        eq = build_equi_shell_pad_np(horizon=5, d_pad=d_pad)
        assert eq.shape == (1, 5, d_pad) and eq.dtype == np.float32
        assert abs(float(eq.mean())) < 1e-6, f"Non-zero mean for d_pad={d_pad}: {eq.mean()}"
        tok_norms = np.linalg.norm(eq[0], axis=-1)
        assert float(np.max(np.abs(tok_norms - math.sqrt(float(d_pad))))) < 1e-5, (
            f"Shell radius mismatch for d_pad={d_pad}: {tok_norms}"
        )
    print("  [TEST 1] Deterministic Equi-Shell exact zero-mean & sqrt(d_pad) radius PASS", flush=True)

    # 2. Algebraic 2-Eval Lower Bound Theorem verification on curved synthetic ghost flow
    #    F(z_a, z_p) = a*(z_a) + g_p^T z_p + alpha * (||z_p||^2 - d_pad)
    rng = np.random.default_rng(2026)
    d_pad = 28
    g_p = rng.normal(0.0, 0.3, size=(d_pad,)).astype(np.float64)
    alpha = 0.08
    a_true = np.array([0.4, -0.3, 0.7, -1.0], dtype=np.float64)

    def synth_flow(z_p: np.ndarray) -> np.ndarray:
        scalar = float(np.dot(g_p, z_p) + alpha * (float(np.dot(z_p, z_p)) - float(d_pad)))
        return a_true + scalar

    # Under z_p ~ N(0, I_28), E[g_p^T z_p] = 0 and E[||z_p||^2 - d_pad] = 0 => exact E[F] = a_true!
    err_zeropad = float(np.linalg.norm(synth_flow(np.zeros(d_pad)) - a_true))
    eq_tok = build_equi_shell_pad_np(horizon=1, d_pad=d_pad)[0, 0].astype(np.float64)
    err_equi_pos = float(np.linalg.norm(synth_flow(+eq_tok) - a_true))
    err_equi_neg = float(np.linalg.norm(synth_flow(-eq_tok) - a_true))
    err_equi_anti2 = float(np.linalg.norm(0.5 * (synth_flow(+eq_tok) + synth_flow(-eq_tok)) - a_true))
    z_rand = rng.normal(0.0, 1.0, size=(d_pad,))
    z_rand_shell = z_rand / np.linalg.norm(z_rand) * math.sqrt(float(d_pad))
    err_ghost_anti2_shell = float(np.linalg.norm(0.5 * (synth_flow(+z_rand_shell) + synth_flow(-z_rand_shell)) - a_true))

    assert err_zeropad > 4.0, f"Expected large ZeroPad shell collapse bias, got {err_zeropad}"
    assert err_equi_pos > 0.1 and err_equi_neg > 0.1, "Expected 1-eval fixed shell 1st-order bias"
    assert err_equi_anti2 < 1e-12, f"Expected exact zero error for EquiAnti2, got {err_equi_anti2}"
    assert err_ghost_anti2_shell < 1e-12, f"Expected exact zero error for on-shell GhostAnti2, got {err_ghost_anti2_shell}"
    print(
        f"  [TEST 2] 2-Eval Lower Bound Theorem synthetic check PASS "
        f"(ZeroPad={err_zeropad:.3f}, +Equi={err_equi_pos:.3f}, EquiAnti2={err_equi_anti2:.1e})",
        flush=True,
    )

    # 3. CRN initial noise invariants across ALL 12 arms (requires torch if installed)
    if torch is not None:
        dev = torch.device("cpu")
        x_def, b_def, k_def = build_arm_init_noise("default_single_k5", 12345, 5, 32, 4, dev)
        assert x_def.shape == (1, 5, 32) and b_def == 1 and k_def == 5

        for slot_arm in GHOST_FLIP_EXTRA_ARMS:
            xs, bs, ks = build_arm_init_noise(slot_arm, 12345, 5, 32, 4, dev)
            assert bs == 1 and ks == 5
            assert float((xs[:, :, :4] - x_def[:, :, :4]).abs().max().item()) == 0.0, f"{slot_arm} altered z_act!"
            assert float((xs[:, :, 4:] - x_def[:, :, 4:]).abs().max().item()) > 0.5, f"{slot_arm} did not change z_pad!"

        xzp, bzp, kzp = build_arm_init_noise("veto1_zeropad_k5", 12345, 5, 32, 4, dev)
        assert bzp == 1 and kzp == 5
        assert float((xzp[:, :, :4] - x_def[:, :, :4]).abs().max().item()) == 0.0
        assert float(xzp[:, :, 4:].abs().max().item()) == 0.0

        xza2, bza2, kza2 = build_arm_init_noise("veto1_zeroall_k2", 12345, 5, 32, 4, dev)
        assert bza2 == 1 and kza2 == 2 and float(xza2.abs().max().item()) == 0.0

        xk10, bk10, kk10 = build_arm_init_noise("veto1_default_k10", 12345, 5, 32, 4, dev)
        assert bk10 == 1 and kk10 == 10 and float((xk10 - x_def).abs().max().item()) == 0.0

        xeq2, beq2, keq2 = build_arm_init_noise("ours_equi_anti2_k5", 12345, 5, 32, 4, dev)
        assert beq2 == 2 and keq2 == 5
        assert float((xeq2[0:1, :, :4] - x_def[:, :, :4]).abs().max().item()) == 0.0
        assert float((xeq2[1:2, :, :4] - x_def[:, :, :4]).abs().max().item()) == 0.0
        assert float((xeq2[0, :, 4:] + xeq2[1, :, 4:]).abs().max().item()) == 0.0

        xgh2, bgh2, kgh2 = build_arm_init_noise("ours_ghost_anti2_k5", 12345, 5, 32, 4, dev)
        assert bgh2 == 2 and kgh2 == 5
        assert float((xgh2[0:1] - x_def).abs().max().item()) == 0.0
        assert float((xgh2[1:2, :, :4] - x_def[:, :, :4]).abs().max().item()) == 0.0
        assert float((xgh2[0, :, 4:] + xgh2[1, :, 4:]).abs().max().item()) == 0.0

        xfa2, bfa2, kfa2 = build_arm_init_noise("veto1_full_anti2_k5", 12345, 5, 32, 4, dev)
        assert bfa2 == 2 and kfa2 == 5 and float((xfa2[0] + xfa2[1]).abs().max().item()) == 0.0

        xind2, bind2, kind2 = build_arm_init_noise("veto1_indep2_k5", 12345, 5, 32, 4, dev)
        assert bind2 == 2 and kind2 == 5
        assert float((xind2[0:1] - x_def).abs().max().item()) == 0.0
        assert float((xind2[1:2, :, :4] - x_def[:, :, :4]).abs().max().item()) > 0.1

        # Affine unnormalization equivalence check
        q01 = torch.tensor([-1.0, -0.5, -2.0, -1.0], dtype=torch.float32)
        q99 = torch.tensor([1.0, 0.8, 1.5, 1.0], dtype=torch.float32)
        u_pre = (xgh2[:, :, :4].mean(dim=0, keepdim=True) + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
        u_post = ((xgh2[:, :, :4] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01).mean(dim=0, keepdim=True)
        assert float((u_pre - u_post).abs().max().item()) < 1e-6
        print("  [TEST 3] All 13-arm CRN initial noise & affine unnorm invariants PASS (torch)", flush=True)
    else:
        print("  [TEST 3] Skipped torch tensor test (torch not installed in local CPU env)", flush=True)

    # 4. Gate-A strict P0-1 hard fuse decision boundary tests (5 scenarios, zero tie/loophole pass!)
    def _mk_res(sr: float) -> Dict[str, Any]:
        return {"pooled_sr_pct": sr}

    def _mk_ga(
        def_sr: float,
        zp: float,
        za5: float,
        za2: float,
        eq1: float,
        k10: float,
        ind2: float,
        fa2: float,
        eq2: float,
        gh2: float,
    ) -> Dict[str, Any]:
        return {
            "default_single_k5": _mk_res(def_sr),
            "veto1_zeropad_k5": _mk_res(zp),
            "veto1_zeroall_k5": _mk_res(za5),
            "veto1_zeroall_k2": _mk_res(za2),
            "veto1_equi_single_k5": _mk_res(eq1),
            "veto1_default_k10": _mk_res(k10),
            "veto1_indep2_k5": _mk_res(ind2),
            "veto1_full_anti2_k5": _mk_res(fa2),
            "ours_equi_anti2_k5": _mk_res(eq2),
            "ours_ghost_anti2_k5": _mk_res(gh2),
        }

    # Case A: Absorbed by 5-step replanning -> MUST EARLY STOP
    v_abs = evaluate_gate_a_verdict(
        _mk_ga(65.62, 65.62, 62.5, 59.38, 65.62, 65.62, 68.75, 65.62, 68.75, 65.62), {"ghost_flip_rate_pct": 6.25}
    )
    assert not v_abs["overall_pass"] and v_abs["decision"] == "EARLY_STOP_GATE_A_CLOSED_LOOP_ABSORBED"
    # Case B: Ours beats default by >=+6.25 pp AND strictly beats all 7 Veto-1/Veto-7 baselines -> PASS
    v_pass = evaluate_gate_a_verdict(
        _mk_ga(62.5, 50.0, 43.75, 40.62, 62.5, 65.62, 65.62, 62.5, 68.75, 71.88), {"ghost_flip_rate_pct": 12.5}
    )
    assert v_pass["beats_default_ge_625pp"] and v_pass["strictly_beats_all_veto1"] and v_pass["overall_pass"]
    # Case C: Ours gains +6.25 pp over default, BUT ties veto1_default_k10 -> MUST FAIL (no ties!)
    v_tie_k10 = evaluate_gate_a_verdict(
        _mk_ga(62.5, 50.0, 50.0, 50.0, 62.5, 68.75, 65.62, 62.5, 68.75, 65.62), {"ghost_flip_rate_pct": 15.62}
    )
    assert v_tie_k10["beats_default_ge_625pp"] and (not v_tie_k10["strictly_beats_all_veto1"]) and (not v_tie_k10["overall_pass"])
    # Case D: High Flip (>=10%) + ZeroPad Collapse (>=12.5 pp) + Ours only +3.125 pp or ties Veto-1 -> MUST FAIL (P0-1 closed!)
    v_no_loophole = evaluate_gate_a_verdict(
        _mk_ga(65.62, 50.0, 46.88, 43.75, 62.5, 65.62, 68.75, 62.5, 68.75, 65.62), {"ghost_flip_rate_pct": 18.75}
    )
    assert v_no_loophole["diag_high_flip_and_zeropad_collapse"] and (not v_no_loophole["overall_pass"])
    # Case E: Ghost Flip Summary + McNemar paired stats
    s_slots = [
        {"pooled_sr_pct": 50.0, "episodes": [{"ep_key": "a|e00", "success": True}, {"ep_key": "b|e00", "success": False}]},
        {"pooled_sr_pct": 100.0, "episodes": [{"ep_key": "a|e00", "success": True}, {"ep_key": "b|e00", "success": True}]},
        {"pooled_sr_pct": 50.0, "episodes": [{"ep_key": "a|e00", "success": True}, {"ep_key": "b|e00", "success": False}]},
        {"pooled_sr_pct": 0.0, "episodes": [{"ep_key": "a|e00", "success": False}, {"ep_key": "b|e00", "success": False}]},
    ]
    fs = compute_ghost_flip_summary(s_slots)
    assert fs["n_flipped"] == 2 and fs["ghost_flip_rate_pct"] == 100.0
    pc = paired_compare(s_slots[1], s_slots[0])
    assert pc["wins"] == 1 and pc["losses"] == 0 and pc["diff_pp"] == 50.0
    print("  [TEST 4] Strict P0-1 Gate-A hard fuse (zero loopholes) & Ghost Flip & McNemar PASS", flush=True)

    # 5. Verify fixed 4x4 stratified panel & lossless 16+34->50 merge bit-exact identity (P1-2)
    mw_cfg_path = W207_DIR / "metaworld_config.json"
    if mw_cfg_path.exists():
        mw_cfg = json.loads(mw_cfg_path.read_text(encoding="utf-8"))
        d2t = mw_cfg["DIFFICULTY_TO_TASKS"]
        all50 = list(mw_cfg["TASK_DESCRIPTIONS"].keys())
        s16 = select_stratified_16_tasks(d2t)
        rem34 = [t for t in all50 if t not in set(s16)]
        assert len(s16) == 16 and len(rem34) == 34 and len(all50) == 50
        print(f"  [TEST 5] Stratified 4x4 MetaWorld panel verified (16+34=50): {s16[:4]} ...", flush=True)

        # Synthetic 50-task full eval vs split (16 + 34) lossless merge exact-equality assertion
        eps_all, ms_all = [], []
        eps_16, ms_16 = [], []
        eps_34, ms_34 = [], []
        s16_set = set(s16)
        for ti, tn in enumerate(all50):
            for tr in range(2):
                ep = {
                    "ep_key": f"{tn}|e{tr:02d}",
                    "env_name": tn,
                    "trial_id": tr,
                    "ep_seed": stable_seed(7, "mw_reset", tn, tr),
                    "success": bool((ti + tr) % 3 != 0),
                    "steps": 20 + (ti % 15),
                }
                ms_val = round(35.0 + 0.3 * ti + 0.1 * tr, 3)
                eps_all.append(ep)
                ms_all.append(ms_val)
                if tn in s16_set:
                    eps_16.append(ep)
                    ms_16.append(ms_val)
                else:
                    eps_34.append(ep)
                    ms_34.append(ms_val)
        direct_50 = summarize_eval_episodes("pi05", "ours_ghost_anti2_k5", eps_all, ms_all, 100.0, d2t, keep_chunk_ms=False)
        part_16 = summarize_eval_episodes("pi05", "ours_ghost_anti2_k5", eps_16, ms_16, 32.5, d2t, keep_chunk_ms=True)
        part_34 = summarize_eval_episodes("pi05", "ours_ghost_anti2_k5", eps_34, ms_34, 67.5, d2t, keep_chunk_ms=True)
        merged_50 = merge_eval_results(part_16, part_34, all50, d2t)
        assert merged_50 == direct_50, f"Lossless merge mismatch!\n{merged_50}\nvs\n{direct_50}"
        print("  [TEST 6] Lossless 16+34->50 merge bit-exact identity verified PASS", flush=True)
    else:
        print("  [TEST 5/6] metaworld_config.json not present locally; skipping panel & merge check", flush=True)

    # 7. Verify BOM-free LF UTF-8 atomic JSON write & self-check script hygiene
    tmp_test = SCRIPT_DIR / "results" / "_unit_test_tmp.json"
    atomic_write_json(tmp_test, {"ok": True, "pi": 3.14})
    raw_b = tmp_test.read_bytes()
    assert not raw_b.startswith(b"\xef\xbb\xbf"), "BOM detected!"
    assert b"\r" not in raw_b, "CRLF detected!"
    tmp_test.unlink()
    print("  [TEST 7] Atomic BOM-free LF UTF-8 JSON write verified PASS", flush=True)
    print("=== ALL LOCAL CPU UNIT TESTS PASSED ===", flush=True)


# =============================================================================
# Main GPU Closed-Loop Orchestrator
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="P101 W2-10 GHOST-FLOW Closed-Loop Paired-CRN Pilot")
    parser.add_argument("--pi05_noise_ckpt", type=str, default=PI05_NOISE_DEFAULT)
    parser.add_argument("--pi05_sde_ckpt", type=str, default=PI05_SDE_DEFAULT)
    parser.add_argument("--pi0_sde_ckpt", type=str, default=PI0_SDE_DEFAULT)
    parser.add_argument("--tokenizer_path", type=str, default=TOKENIZER_DEFAULT)
    parser.add_argument("--mw_config_json", type=str, default=str(W207_DIR / "metaworld_config.json"))
    parser.add_argument("--out_json", type=str, default=OUT_JSON_DEFAULT)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trials_per_task", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--replan_steps", type=int, default=5)
    parser.add_argument("--unit_test", action="store_true", help="Run local pure-CPU unit tests (zero GPU, zero sim).")
    parser.add_argument("--audit_only", action="store_true", help="Load Pi0.5 on CPU and run batch=2 KV-shared + FP32 checks.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.unit_test:
        run_local_unit_tests()
        return

    assert torch is not None, "PyTorch is required for --audit_only or GPU closed-loop execution."
    for p in (str(SCRIPT_DIR), str(W207_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from run_p90_mw_rl_anatomy_pilot import (
        RLinfPi05MetaWorldFP32Engine,
        _make_mw_env,
        _reset_mw_crn,
    )
    from run_p91_pi0_mw_rl_anatomy_pilot import RLinfPi0MetaWorldFP32Engine

    out_path = pathlib.Path(args.out_json)
    mw_cfg = json.loads(pathlib.Path(args.mw_config_json).read_text(encoding="utf-8"))
    task_descriptions: Dict[str, str] = mw_cfg["TASK_DESCRIPTIONS"]
    difficulty_to_tasks: Dict[str, List[str]] = mw_cfg["DIFFICULTY_TO_TASKS"]
    all_50_tasks = list(task_descriptions.keys())
    assert len(all_50_tasks) == 50
    strat16_tasks = select_stratified_16_tasks(difficulty_to_tasks)

    payload: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["config"] = vars(args)
    payload["stratified_16_tasks"] = strat16_tasks
    payload.setdefault("safety_checks", {})
    payload.setdefault("gate_a_n32_pi05_flownoise", {})
    payload.setdefault("full_n100_pi05_flownoise", {})
    payload.setdefault("full_n100_pi05_flowsde", {})
    payload.setdefault("full_n100_pi0_flowsde", {})

    device = "cpu" if args.audit_only else "cuda"
    print(f"=== [STAGE 0] Loading Pi0.5-MW-FlowNoise on {device} (Strict FP32) ===", flush=True)
    eng_noise = RLinfPi05MetaWorldFP32Engine(
        ckpt_dir=args.pi05_noise_ckpt,
        tokenizer_path=args.tokenizer_path,
        action_horizon=5,
        num_steps=5,
        max_token_len=200,
        norm_mode="quantile",
        device=device,
    )
    sha_noise_before = _backbone_checksum(eng_noise.model)
    payload["safety_checks"]["pi05_flownoise_batch2_equiv"] = assert_batch2_kv_equivalence(eng_noise, arch="pi05")
    payload["safety_checks"]["pi05_flownoise_sha256_before"] = sha_noise_before
    atomic_write_json(out_path, payload)

    if args.audit_only:
        assert _backbone_checksum(eng_noise.model) == sha_noise_before, "Backbone drift in --audit_only!"
        print("=== --audit_only COMPLETE (STRICT FP32, BATCH=2 EQUIV, ZERO DRIFT) ===", flush=True)
        return

    # Bit-exact MetaWorld CRN assertion (SAC Redline 5)
    chk_task = strat16_tasks[0]
    chk_mk = stable_seed(args.seed, "mw_make", chk_task)
    chk_ep0 = stable_seed(args.seed, "mw_reset", chk_task, 0)
    chk_ep1 = stable_seed(args.seed, "mw_reset", chk_task, 1)
    ea = _make_mw_env(chk_task, make_seed=chk_mk)
    oa0 = _reset_mw_crn(ea, trial_id=0, ep_seed=chk_ep0)
    oa1 = _reset_mw_crn(ea, trial_id=1, ep_seed=chk_ep1)
    ea.close()
    eb = _make_mw_env(chk_task, make_seed=chk_mk)
    ob0 = _reset_mw_crn(eb, trial_id=0, ep_seed=chk_ep0)
    ob1 = _reset_mw_crn(eb, trial_id=1, ep_seed=chk_ep1)
    eb.close()
    cross_diff = max(float(np.max(np.abs(oa0 - ob0))), float(np.max(np.abs(oa1 - ob1))))
    trial_diff = float(np.max(np.abs(oa0 - oa1)))
    assert cross_diff == 0.0, f"CRN cross-instance mismatch: {cross_diff}"
    assert trial_diff > 1e-3, f"Cross-trial diversity failed: {trial_diff}"
    payload["safety_checks"]["env_crn"] = {
        "task": chk_task,
        "cross_instance_diff": cross_diff,
        "trial0_vs_trial1_diff": round(trial_diff, 6),
        "pass": True,
    }
    print(f"  [ENV CRN CHECK] PASS (cross_diff=0.0, trial_diff={trial_diff:.4f})", flush=True)

    # =========================================================================
    # GATE A (15-Min Hard Fuse): Fixed 4x4 Stratified 16 tasks x 2 = n=32 CRN
    #   10 main arms + 3 extra ghost-flip slots (slot 0 == default_single_k5)
    # =========================================================================
    gate_a_all_arms = ALL_10_ARMS + GHOST_FLIP_EXTRA_ARMS
    print("=== [GATE A] Pi0.5-MW-FlowNoise Fixed 4x4 Stratified n=32 Paired CRN (10 arms + 3 flip slots) ===", flush=True)
    for arm in gate_a_all_arms:
        if arm in payload["gate_a_n32_pi05_flownoise"]:
            print(
                f"  [SKIP CACHED GATE A] {arm}: {payload['gate_a_n32_pi05_flownoise'][arm]['pooled_sr_pct']}%",
                flush=True,
            )
            continue
        payload["gate_a_n32_pi05_flownoise"][arm] = eval_arm(
            engine=eng_noise,
            arch="pi05",
            arm_name=arm,
            task_list=strat16_tasks,
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            trials_per_task=args.trials_per_task,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
            make_mw_env_fn=_make_mw_env,
            reset_mw_crn_fn=_reset_mw_crn,
            keep_chunk_ms=True,
        )
        atomic_write_json(out_path, payload)

    ga = payload["gate_a_n32_pi05_flownoise"]
    ga_flip = compute_ghost_flip_summary(
        [ga["default_single_k5"], ga["ghost_flip_slot1"], ga["ghost_flip_slot2"], ga["ghost_flip_slot3"]]
    )
    ga_verdict = evaluate_gate_a_verdict(ga, ga_flip)
    payload["gate_a_ghost_flip_summary"] = ga_flip
    payload["gate_a_summary_table"] = _build_summary_rows(ga, ALL_10_ARMS)
    payload["gate_a_verdict"] = ga_verdict
    print(f"=== [GATE A GHOST FLIP] {json.dumps(ga_flip)} ===", flush=True)
    print(f"=== [GATE A VERDICT]    {json.dumps(ga_verdict)} ===", flush=True)

    if not ga_verdict["overall_pass"]:
        assert _backbone_checksum(eng_noise.model) == sha_noise_before, "Pi0.5-FlowNoise backbone drift!"
        payload["verdict"] = "EARLY_STOP_GATE_A_CLOSED_LOOP_ABSORBED"
        atomic_write_json(out_path, payload)
        print("=== HARD FUSE TRIGGERED (EARLY_STOP_GATE_A_CLOSED_LOOP_ABSORBED) — GPU RELEASED ===", flush=True)
        return

    # =========================================================================
    # FULL SCALE-UP PART 1: Pi0.5-MW-FlowNoise Official MT50 n=100 Paired CRN
    #   Losslessly reuses Gate-A 16 tasks (n=32) + evaluates only remaining 34 tasks (n=68)
    # =========================================================================
    strat16_set = set(strat16_tasks)
    remaining_34_tasks = [t for t in all_50_tasks if t not in strat16_set]
    assert len(remaining_34_tasks) == 34
    print(
        "=== [FULL PART 1] Pi0.5-MW-FlowNoise Remaining 34 Tasks (n=68) + Lossless Merge w/ Gate-A 16 Tasks -> MT50 n=100 ===",
        flush=True,
    )
    for arm in gate_a_all_arms:
        if arm in payload["full_n100_pi05_flownoise"]:
            print(
                f"  [SKIP CACHED PART 1] {arm}: {payload['full_n100_pi05_flownoise'][arm]['pooled_sr_pct']}%",
                flush=True,
            )
            continue
        rem_res = eval_arm(
            engine=eng_noise,
            arch="pi05",
            arm_name=arm,
            task_list=remaining_34_tasks,
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            trials_per_task=args.trials_per_task,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
            make_mw_env_fn=_make_mw_env,
            reset_mw_crn_fn=_reset_mw_crn,
            keep_chunk_ms=True,
        )
        merged_res = merge_eval_results(
            cached_16=payload["gate_a_n32_pi05_flownoise"][arm],
            remaining_34=rem_res,
            all_50_tasks=all_50_tasks,
            difficulty_to_tasks=difficulty_to_tasks,
        )
        print(
            f"  [MERGED MT50 n=100 | {arm:22s}] Pooled={merged_res['pooled_sr_pct']:5.1f}% "
            f"({merged_res['n_success']:3d}/{merged_res['n_total']}) | Macro4={merged_res['macro4_sr_pct']:5.1f}% | "
            f"{merged_res['latency_ms_per_chunk']['mean']:5.1f} ms/chunk",
            flush=True,
        )
        payload["full_n100_pi05_flownoise"][arm] = merged_res
        atomic_write_json(out_path, payload)

    assert _backbone_checksum(eng_noise.model) == sha_noise_before, "Pi0.5-FlowNoise backbone drift!"
    fn_full = payload["full_n100_pi05_flownoise"]
    payload["full_pi05_flownoise_ghost_flip"] = compute_ghost_flip_summary(
        [fn_full["default_single_k5"], fn_full["ghost_flip_slot1"], fn_full["ghost_flip_slot2"], fn_full["ghost_flip_slot3"]]
    )
    payload["summary_full_pi05_flownoise"] = _build_summary_rows(fn_full, ALL_10_ARMS)
    atomic_write_json(out_path, payload)

    del eng_noise
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # FULL SCALE-UP PART 2: Pi0.5-MW-FlowSDE on Official MT50 n=100 (Cross-Algo)
    # =========================================================================
    print("=== [FULL PART 2] Pi0.5-MW-FlowSDE Official MT50 n=100 Paired CRN (7 arms) ===", flush=True)
    eng_sde = RLinfPi05MetaWorldFP32Engine(
        ckpt_dir=args.pi05_sde_ckpt,
        tokenizer_path=args.tokenizer_path,
        action_horizon=5,
        num_steps=5,
        max_token_len=200,
        norm_mode="quantile",
        device="cuda",
    )
    sha_sde_before = _backbone_checksum(eng_sde.model)
    payload["safety_checks"]["pi05_flowsde_batch2_equiv"] = assert_batch2_kv_equivalence(eng_sde, arch="pi05")
    for arm in PI05_SDE_ARMS:
        if arm in payload["full_n100_pi05_flowsde"]:
            print(
                f"  [SKIP CACHED PART 2] {arm}: {payload['full_n100_pi05_flowsde'][arm]['pooled_sr_pct']}%",
                flush=True,
            )
            continue
        payload["full_n100_pi05_flowsde"][arm] = eval_arm(
            engine=eng_sde,
            arch="pi05",
            arm_name=arm,
            task_list=all_50_tasks,
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            trials_per_task=args.trials_per_task,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
            make_mw_env_fn=_make_mw_env,
            reset_mw_crn_fn=_reset_mw_crn,
        )
        atomic_write_json(out_path, payload)

    assert _backbone_checksum(eng_sde.model) == sha_sde_before, "Pi0.5-FlowSDE backbone drift!"
    payload["summary_full_pi05_flowsde"] = _build_summary_rows(payload["full_n100_pi05_flowsde"], PI05_SDE_ARMS)
    atomic_write_json(out_path, payload)

    del eng_sde
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # FULL SCALE-UP PART 3: Pi0-MW-FlowSDE (No adaRMS) MT50 n=100 (Double Dissociation)
    # =========================================================================
    print("=== [FULL PART 3] Pi0-MW-FlowSDE (No adaRMS) Official MT50 n=100 Paired CRN (6 arms) ===", flush=True)
    eng_pi0 = RLinfPi0MetaWorldFP32Engine(
        ckpt_dir=args.pi0_sde_ckpt,
        tokenizer_path=args.tokenizer_path,
        action_horizon=5,
        num_steps=5,
        max_token_len=48,
        norm_mode="mean_std",
        device="cuda",
    )
    sha_pi0_before = _backbone_checksum(eng_pi0.model)
    payload["safety_checks"]["pi0_flowsde_batch2_equiv"] = assert_batch2_kv_equivalence(eng_pi0, arch="pi0")
    for arm in PI0_SDE_ARMS:
        if arm in payload["full_n100_pi0_flowsde"]:
            print(
                f"  [SKIP CACHED PART 3] {arm}: {payload['full_n100_pi0_flowsde'][arm]['pooled_sr_pct']}%",
                flush=True,
            )
            continue
        payload["full_n100_pi0_flowsde"][arm] = eval_arm(
            engine=eng_pi0,
            arch="pi0",
            arm_name=arm,
            task_list=all_50_tasks,
            task_descriptions=task_descriptions,
            difficulty_to_tasks=difficulty_to_tasks,
            trials_per_task=args.trials_per_task,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            seed=args.seed,
            make_mw_env_fn=_make_mw_env,
            reset_mw_crn_fn=_reset_mw_crn,
        )
        atomic_write_json(out_path, payload)

    assert _backbone_checksum(eng_pi0.model) == sha_pi0_before, "Pi0-FlowSDE backbone drift!"
    payload["summary_full_pi0_flowsde"] = _build_summary_rows(payload["full_n100_pi0_flowsde"], PI0_SDE_ARMS)

    # Head-to-head key paired comparisons for manuscript tables
    payload["head_to_head_pi05_flownoise"] = {
        "equi_anti2_vs_default": paired_compare(fn_full["ours_equi_anti2_k5"], fn_full["default_single_k5"]),
        "ghost_anti2_vs_default": paired_compare(fn_full["ours_ghost_anti2_k5"], fn_full["default_single_k5"]),
        "equi_anti2_vs_equi_single": paired_compare(fn_full["ours_equi_anti2_k5"], fn_full["veto1_equi_single_k5"]),
        "ghost_anti2_vs_zeropad": paired_compare(fn_full["ours_ghost_anti2_k5"], fn_full["veto1_zeropad_k5"]),
        "ghost_anti2_vs_zeroall_k5": paired_compare(fn_full["ours_ghost_anti2_k5"], fn_full["veto1_zeroall_k5"]),
        "ghost_anti2_vs_zeroall_k2": paired_compare(fn_full["ours_ghost_anti2_k5"], fn_full["veto1_zeroall_k2"]),
        "ghost_anti2_vs_default_k10": paired_compare(fn_full["ours_ghost_anti2_k5"], fn_full["veto1_default_k10"]),
        "equi_anti2_vs_default_k10": paired_compare(fn_full["ours_equi_anti2_k5"], fn_full["veto1_default_k10"]),
        "ghost_anti2_vs_indep2": paired_compare(fn_full["ours_ghost_anti2_k5"], fn_full["veto1_indep2_k5"]),
        "ghost_anti2_vs_full_anti2": paired_compare(fn_full["ours_ghost_anti2_k5"], fn_full["veto1_full_anti2_k5"]),
    }
    payload["head_to_head_double_dissociation_zeropad"] = {
        "pi05_flownoise_zeropad_vs_default": paired_compare(fn_full["veto1_zeropad_k5"], fn_full["default_single_k5"]),
        "pi05_flowsde_zeropad_vs_default": paired_compare(
            payload["full_n100_pi05_flowsde"]["veto1_zeropad_k5"],
            payload["full_n100_pi05_flowsde"]["default_single_k5"],
        ),
        "pi0_flowsde_zeropad_vs_default": paired_compare(
            payload["full_n100_pi0_flowsde"]["veto1_zeropad_k5"],
            payload["full_n100_pi0_flowsde"]["default_single_k5"],
        ),
    }
    payload["verdict"] = "P101_W210_GHOST_FLOW_FULL_COMPLETE"
    atomic_write_json(out_path, payload)
    print("=== [P101 W2-10 GHOST-FLOW FULL COMPLETE] ===", flush=True)


if __name__ == "__main__":
    main()
