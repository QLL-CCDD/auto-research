#!/usr/bin/env python3
"""
Wave 2 / W2-08 (TIME-ARROW: Even-Odd Time-Reversal Decomposition of Zero-Shot VLM Robot Rewards)
Pre-Registered Gate A + Part 2 Closed-Loop BoN Pilot (Strict FP32, Zero-Privilege).

Verbatim alignment with official `TOPReward` (Chen, Fox, Krishna et al., arXiv:2602.19313v2,
github.com/TOPReward/TOPReward `topreward/clients/qwen.py`):
  - Exact prompt (`add_chat_template=False`):
      prompt_text = "The above video shows a robot manipulation trajectory that completes the following task: "
      instruction_suffix = f"{instruction} Decide whether the above statement is True or not. The answer is: True"
  - Context-exact Byte-Level BPE token extraction (`"The answer is: True"` vs `"The answer is: False"`)
    handling leading-space `ĠTrue` / `ĠFalse` cleanly.

Implements ALL SAC (97fcb750) Forensic Redlines & P0-1..P1-5 Audit Fixes:
  - P0-1 (Natural Variable-Length Physical Stride Sampling):
      * LIBERO rollouts sampled at fixed physical stride (`frame_stride=16` steps, min 2, max 28 frames),
        preserving genuine duration differences between fast successes (~6-10 frames) and long timeout
        failures (~15-28 frames). Only `veto1_uniform_m*` / `ours_timearrow_unif_logodds` resample to fixed M.
  - P0-2 (Context-Exact Leading-Space BPE Token Extraction):
      * `extract_true_false_token_ids(tokenizer)` verifies shared prefix on `"The answer is: True"` vs
        `"The answer is: False"` and extracts exact trailing token IDs (`ĠTrue` / `ĠFalse`).
  - P0-3 (Dual-Backbone `--backbone both` SmolVLA + Pi0.5 + `n_mixed_groups` Audit):
      * Collects real 3D on-policy rollouts from BOTH `SmolVLA` (4 suites) and strong `Pi0.5 (3.3B)`
        (`libero_10` + `libero_goal`), explicitly auditing `n_mixed_groups` (`1 <= sum(succ) <= N-1`)
        and per-backbone metrics.
  - P0-4 (Full Pareto Audit: `0.5x EndpointOdd` + Closed-Loop `BoN4_SR` Built Into Gate A2):
      * Separately tracks full-video `2x` odd vs lightweight 2-frame `0.5x` `EndpointOdd`, and enforces
        anti-decoupling closed-loop `BoN4_SR` gate (Veto-5) alongside AUROC & `1<=t<T` Reversed-Prefix VOC.
  - P1-5 (Step 0 VLM Preflight Dummy Forward + Peak VRAM Audit Before Any Rollout):
      * Verifies VLM loading, strict `torch.float32`, BPE token assertion, and peak VRAM (< 45 GiB)
        on a max-length `28 x 224 x 224` dummy clip at t=0s before burning any simulation compute.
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

TOPREWARD_PROMPT_PREFIX = "The above video shows a robot manipulation trajectory that completes the following task: "
TOPREWARD_SUFFIX_TMPL = "{instruction} Decide whether the above statement is True or not. The answer is: True"

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}

ALL_METHODS = [
    "topreward_official",
    "veto1_pixel_l2",
    "veto1_logodds",
    "veto1_uniform_m",
    "veto1_uniform_m_logodds",
    "veto1_final_frame",
    "veto1_endpoint_pair",
    "veto1_endpoint_odd_raw",
    "veto1_endpoint_odd_logodds",
    "veto1_frozen_subtracted",
    "ours_timearrow_raw",
    "ours_timearrow_logodds",
    "ours_timearrow_unif_logodds",
]

# Non-antisymmetric <=1x compute baselines (strict Veto-1 baseline tier)
VETO1_1X_METHODS = [
    "veto1_pixel_l2",
    "veto1_logodds",
    "veto1_uniform_m",
    "veto1_uniform_m_logodds",
    "veto1_final_frame",
    "veto1_endpoint_pair",
]

# Lightweight 2-frame odd decomposition (0.5x NFE) — audited head-to-head against full-video 2x odd
ENDPOINT_ODD_METHODS = [
    "veto1_endpoint_odd_raw",
    "veto1_endpoint_odd_logodds",
]

FULLVIDEO_ODD_METHODS = [
    "ours_timearrow_raw",
    "ours_timearrow_logodds",
    "ours_timearrow_unif_logodds",
]

# Full antisymmetric odd-decomposition family (both 0.5x 2-frame and 2x full-video)
ALL_ODD_FAMILY_METHODS = ENDPOINT_ODD_METHODS + FULLVIDEO_ODD_METHODS


def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def save_json_utf8(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def exact_mcnemar_two_sided(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    numer = sum(math.comb(n, i) for i in range(k + 1))
    return float(min(1.0, 2.0 * numer / float(1 << n)))


def extract_true_false_token_ids(tokenizer: Any) -> Tuple[int, int]:
    """
    SAC P0-2 fix: Context-exact Byte-Level BPE token extraction handling leading-space `ĠTrue` / `ĠFalse`.
    Verifies identical prefix on `"The answer is: True"` vs `"The answer is: False"` and returns trailing IDs.
    """
    ids_t = list(tokenizer.encode("The answer is: True", add_special_tokens=False))
    ids_f = list(tokenizer.encode("The answer is: False", add_special_tokens=False))
    assert len(ids_t) >= 2 and len(ids_f) >= 2, f"Unexpected short tokenization: {ids_t} vs {ids_f}"
    assert ids_t[:-1] == ids_f[:-1], f"Context prefix mismatch for True/False: {ids_t} vs {ids_f}"
    assert ids_t[-1] != ids_f[-1], f"True and False collapsed to same token ID: {ids_t[-1]}"
    return int(ids_t[-1]), int(ids_f[-1])


def sample_natural_stride_frames(
    raw_frames: Sequence[np.ndarray],
    stride: int = 16,
    min_frames: int = 2,
    max_frames: int = 28,
) -> List[np.ndarray]:
    """
    SAC P0-1 fix: Fixed physical step-stride sampling preserving genuine trajectory duration differences
    between fast successes and long timeout failures (never squashes all episodes to identical length).
    Always retains t=0 and terminal t=end; only downsamples further if len exceeds `max_frames`.
    """
    n = len(raw_frames)
    if n == 0:
        raise ValueError("Empty raw_frames")
    if n == 1:
        return [raw_frames[0]] * min_frames
    indices = list(range(0, n, max(1, int(stride))))
    if indices[-1] != n - 1:
        indices.append(n - 1)
    if len(indices) < min_frames:
        indices = [0, n - 1]
    if len(indices) > max_frames:
        pos = np.linspace(0, len(indices) - 1, max_frames)
        indices = [indices[int(round(p))] for p in pos]
    return [raw_frames[i] for i in indices]


def uniform_resample_frames(frames: Sequence[np.ndarray], m: int) -> List[np.ndarray]:
    """Uniformly sample exactly `m` frames (preserving first & last endpoints when len >= 2)."""
    n = len(frames)
    if n == 0:
        raise ValueError("Empty frame sequence")
    if n == 1:
        return [frames[0]] * m
    idx = np.linspace(0, n - 1, m)
    return [frames[int(round(i))] for i in idx]


def build_prefix_lengths(num_frames: int, num_prefixes: int = 6) -> List[int]:
    """Uniformly spaced prefix lengths from 2 to `num_frames` (Qwen3-VL temporal patch requires >=2)."""
    if num_frames <= 2:
        return [num_frames]
    raw = np.linspace(2, num_frames, min(num_prefixes, num_frames - 1), dtype=int)
    return sorted({int(x) for x in raw})


def spearman_voc(values: Sequence[float], targets: Sequence[float]) -> float:
    """Exact rank-based Spearman correlation matching official `topreward/metrics/voc.py` (0.0 if constant)."""
    v = np.asarray(values, dtype=np.float64)
    t = np.asarray(targets, dtype=np.float64)
    if v.size < 2 or v.shape != t.shape:
        return 0.0
    if np.allclose(v, v[0], atol=1e-12) or np.allclose(t, t[0], atol=1e-12):
        return 0.0

    def _avg_ranks(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty_like(x, dtype=np.float64)
        n = len(x)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(x[order[j + 1]] - x[order[i]]) <= 1e-12:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        return ranks

    rv = _avg_ranks(v)
    rt = _avg_ranks(t)
    rv -= rv.mean()
    rt -= rt.mean()
    denom = float(np.linalg.norm(rv) * np.linalg.norm(rt))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(rv, rt) / denom, -1.0, 1.0))


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact Mann-Whitney U AUROC with tie handling (returns 0.5 if single class)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(np.isclose(p, neg, atol=1e-12)))
    return float(wins / (len(pos) * len(neg)))


def paired_bootstrap_auroc_diff(
    scores_b: Sequence[float],
    scores_a: Sequence[float],
    labels: Sequence[int],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap test for AUROC(b) - AUROC(a) on identical trajectory labels."""
    sb = np.asarray(scores_b, dtype=np.float64)
    sa = np.asarray(scores_a, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    auc_b = compute_auroc(sb, y)
    auc_a = compute_auroc(sa, y)
    diff = auc_b - auc_a
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if np.all(yb == yb[0]):
            continue
        diffs.append(compute_auroc(sb[idx], yb) - compute_auroc(sa[idx], yb))
    if not diffs:
        return {"auroc_b": round(auc_b, 4), "auroc_a": round(auc_a, 4), "diff": round(diff, 4), "p_two_sided": 1.0}
    arr = np.asarray(diffs, dtype=np.float64)
    p_pos = float(np.mean(arr <= 0.0))
    p_neg = float(np.mean(arr >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "auroc_b": round(auc_b, 4),
        "auroc_a": round(auc_a, 4),
        "diff": round(diff, 4),
        "ci95_lo": round(float(np.percentile(arr, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(arr, 97.5)), 4),
        "p_two_sided": round(p_two, 6),
    }


def score_trajectory_all_methods(
    frames: List[np.ndarray],
    instruction: str,
    scorer_fn: Callable[[List[np.ndarray], str], Tuple[float, float]],
    num_prefixes: int = 6,
    uniform_m: int = 6,
    final_only: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate ALL 13 methods cleanly on a single trajectory `frames` (natural variable length N >= 2).
    `scorer_fn(clip_frames, instruction)` returns `(log_p_true, log_p_false)` from a single VLM forward pass.
    """
    n_frames = len(frames)
    prefix_lengths = [n_frames] if final_only else build_prefix_lengths(n_frames, num_prefixes=num_prefixes)

    cache: Dict[bytes, Tuple[float, float]] = {}

    def eval_clip(clip: List[np.ndarray]) -> Tuple[float, float]:
        if len(clip) == 1:
            clip = [clip[0], clip[0]]
        h = hashlib.blake2b(digest_size=16)
        h.update(instruction.encode("utf-8"))
        h.update(len(clip).to_bytes(4, "little"))
        for fr in clip:
            h.update(fr.shape[0].to_bytes(2, "little"))
            h.update(fr.shape[1].to_bytes(2, "little"))
            h.update(np.ascontiguousarray(fr).tobytes())
        key = h.digest()
        if key not in cache:
            cache[key] = scorer_fn(clip, instruction)
        return cache[key]

    curves: Dict[str, List[float]] = {m: [] for m in ALL_METHODS}
    f0 = frames[0]

    for L in prefix_lengths:
        pref = frames[:L]
        pref_rev = list(reversed(pref))
        pref_unif = uniform_resample_frames(pref, uniform_m)
        pref_unif_rev = list(reversed(pref_unif))
        frozen = [f0] * L
        ft = pref[-1]

        # 1) Forward natural-length prefix (1x NFE -> topreward_official + veto1_logodds)
        lp_t_fwd, lp_f_fwd = eval_clip(pref)
        lo_fwd = lp_t_fwd - lp_f_fwd

        # 2) Reversed natural-length prefix (2nd pass for full-video R_odd)
        lp_t_rev, lp_f_rev = eval_clip(pref_rev)
        lo_rev = lp_t_rev - lp_f_rev

        # 3) Constant-length uniform M frames (1x NFE -> veto1_uniform_m + veto1_uniform_m_logodds)
        lp_t_unif, lp_f_unif = eval_clip(pref_unif)
        lo_unif = lp_t_unif - lp_f_unif

        # 4) Reversed constant-length uniform M frames (ours_timearrow_unif_logodds)
        lp_t_urev, lp_f_urev = eval_clip(pref_unif_rev)
        lo_urev = lp_t_urev - lp_f_urev

        # 5) Frozen length-matched control [I_0]^L (length-only ablation)
        lp_t_frz, _ = eval_clip(frozen)

        # 6) Final frame only [I_t, I_t] (~0.12x NFE)
        lp_t_fin, lp_f_fin = eval_clip([ft, ft])
        lo_fin = lp_t_fin - lp_f_fin

        # 7) Endpoint pair [I_0, I_t] and reversed [I_t, I_0] (~0.25x / ~0.50x NFE)
        lp_t_ep, lp_f_ep = eval_clip([f0, ft])
        lo_ep = lp_t_ep - lp_f_ep
        lp_t_epr, lp_f_epr = eval_clip([ft, f0])
        lo_epr = lp_t_epr - lp_f_epr

        # 8) 0-VLM Pixel L2 distance
        pix_l2 = float(np.mean((ft.astype(np.float32) - f0.astype(np.float32)) ** 2) ** 0.5 / 255.0)

        curves["topreward_official"].append(float(lp_t_fwd))
        curves["veto1_pixel_l2"].append(pix_l2)
        curves["veto1_logodds"].append(float(lo_fwd))
        curves["veto1_uniform_m"].append(float(lp_t_unif))
        curves["veto1_uniform_m_logodds"].append(float(lo_unif))
        curves["veto1_final_frame"].append(float(lo_fin))
        curves["veto1_endpoint_pair"].append(float(lo_ep))
        curves["veto1_endpoint_odd_raw"].append(float(0.5 * (lp_t_ep - lp_t_epr)))
        curves["veto1_endpoint_odd_logodds"].append(float(0.5 * (lo_ep - lo_epr)))
        curves["veto1_frozen_subtracted"].append(float(lp_t_fwd - lp_t_frz))
        curves["ours_timearrow_raw"].append(float(0.5 * (lp_t_fwd - lp_t_rev)))
        curves["ours_timearrow_logodds"].append(float(0.5 * (lo_fwd - lo_rev)))
        curves["ours_timearrow_unif_logodds"].append(float(0.5 * (lo_unif - lo_urev)))

    return {
        "n_frames": int(n_frames),
        "prefix_lengths": prefix_lengths,
        "curves": curves,
        "final_scores": {m: float(curves[m][-1]) for m in ALL_METHODS},
        "vlm_forward_calls": len(cache),
    }


def evaluate_bon_selection(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Zero-privileged Best-of-N closed-loop trajectory selection evaluation (with SAC P0-3 `n_mixed_groups` audit).
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(rec["group_id"], []).append(rec)

    gids = sorted(groups.keys())
    n_groups = len(gids)
    oracle_flags = [int(any(r["success"] == 1 for r in groups[g])) for g in gids]
    single_flags = [int(groups[g][0]["success"]) for g in gids]

    mixed_gids = [g for g in gids if 0 < sum(r["success"] for r in groups[g]) < len(groups[g])]
    all_succ_gids = [g for g in gids if sum(r["success"] for r in groups[g]) == len(groups[g])]
    all_fail_gids = [g for g in gids if sum(r["success"] for r in groups[g]) == 0]
    mean_cand_sr = float(np.mean([r["success"] for r in records])) * 100.0 if records else 0.0

    per_method: Dict[str, Any] = {
        "n_groups": n_groups,
        "n_mixed_groups": len(mixed_gids),
        "n_all_succ_groups": len(all_succ_gids),
        "n_all_fail_groups": len(all_fail_gids),
        "oracle_bon_sr_pct": round(100.0 * sum(oracle_flags) / max(1, n_groups), 2),
        "single_rollout_sr_pct": round(100.0 * sum(single_flags) / max(1, n_groups), 2),
        "mean_candidate_sr_pct": round(mean_cand_sr, 2),
        "methods": {},
        "mcnemar_vs_topreward": {},
        "mcnemar_vs_best_1x": {},
    }

    flags_by_method: Dict[str, List[int]] = {}
    for m in ALL_METHODS:
        sel_flags: List[int] = []
        mixed_hits = 0
        for g in gids:
            best_rec = max(groups[g], key=lambda r: r["scores"]["final_scores"][m])
            hit = int(best_rec["success"])
            sel_flags.append(hit)
            if g in mixed_gids:
                mixed_hits += hit
        flags_by_method[m] = sel_flags
        per_method["methods"][m] = {
            "succ": int(sum(sel_flags)),
            "n": n_groups,
            "sr_pct": round(100.0 * sum(sel_flags) / max(1, n_groups), 2),
            "mixed_succ": int(mixed_hits),
            "mixed_n": len(mixed_gids),
            "mixed_sr_pct": round(100.0 * mixed_hits / max(1, len(mixed_gids)), 2) if mixed_gids else 0.0,
        }

    top_flags = flags_by_method["topreward_official"]
    best_1x_m = max(VETO1_1X_METHODS, key=lambda m: per_method["methods"][m]["sr_pct"])
    best_1x_flags = flags_by_method[best_1x_m]
    per_method["best_1x_method"] = best_1x_m

    for m in ALL_METHODS:
        if m == "topreward_official":
            continue
        mf = flags_by_method[m]
        n10 = sum(1 for a, b in zip(top_flags, mf) if (a == 0 and b == 1))
        n01 = sum(1 for a, b in zip(top_flags, mf) if (a == 1 and b == 0))
        per_method["mcnemar_vs_topreward"][m] = {
            "delta_pp": round(100.0 * (n10 - n01) / max(1, n_groups), 2),
            "n_wins": n10,
            "n_losses": n01,
            "exact_mcnemar_p": round(exact_mcnemar_two_sided(n10, n01), 6),
        }
        b10 = sum(1 for a, b in zip(best_1x_flags, mf) if (a == 0 and b == 1))
        b01 = sum(1 for a, b in zip(best_1x_flags, mf) if (a == 1 and b == 0))
        per_method["mcnemar_vs_best_1x"][m] = {
            "delta_pp": round(100.0 * (b10 - b01) / max(1, n_groups), 2),
            "n_wins": b10,
            "n_losses": b01,
            "exact_mcnemar_p": round(exact_mcnemar_two_sided(b10, b01), 6),
        }
    return per_method


# =============================================================================
# 0-GPU Mathematical & SAC P0-1..P0-4 Unit Test Suite (--unit_test)
# =============================================================================
def run_unit_tests() -> None:
    """
    Verifies ALL SAC forensic redlines & P0 fixes with 0 GPU:
      U1) Exact algebraic invariants audit (t=T endpoint & frozen [I_0]^t == 0).
      U2) SAC Redline 1 non-trivial intermediate reversed prefix (1 <= t < T, suffix != prefix).
      U3) Success vs Empty-Hand Phantom Transport separation.
      U4) Statistical tests (`exact_mcnemar_two_sided`, `compute_auroc`, `n_mixed_groups`).
      U5) SAC P0-1 natural variable-length stride sampling: short fast success (7 frames) vs
          long timeout empty-grasp failure (19 frames) — proves `sample_natural_stride_frames`
          preserves genuine duration gap and exposes `topreward_official` length-bias inversion!
      U6) SAC P0-2 Byte-Level BPE leading-space token extraction (`" True"` != `"True"`).
    """
    def make_frame(obj_s: float, arm_a: float) -> np.ndarray:
        fr = np.zeros((4, 4, 3), dtype=np.uint8)
        fr[:, :, 0] = int(round(np.clip(obj_s, 0.0, 1.0) * 255.0))
        fr[:, :, 1] = int(round(np.clip(arm_a, 0.0, 1.0) * 255.0))
        return fr

    def surrogate_vlm(clip: List[np.ndarray], _instr: str) -> Tuple[float, float]:
        L = len(clip)
        obj_s = [float(f[0, 0, 0]) / 255.0 for f in clip]
        arm_a = [float(f[0, 0, 1]) / 255.0 for f in clip]
        arm_motion = sum(abs(arm_a[i + 1] - arm_a[i]) for i in range(L - 1)) / max(1, L - 1)
        causal_delta = obj_s[-1] - obj_s[0]
        lp_true = -2.0 + 0.18 * L + 2.50 * arm_motion + 1.40 * causal_delta
        lp_false = -1.0 - 0.04 * L - 0.40 * arm_motion - 1.10 * causal_delta
        return float(lp_true), float(lp_false)

    N = 12
    succ_traj = [make_frame(i / (N - 1), i / (N - 1)) for i in range(N)]
    frozen_traj = [make_frame(0.0, 0.0) for _ in range(N)]
    rev_traj = list(reversed(succ_traj))
    empty_traj = [make_frame(0.0, i / (N - 1)) for i in range(N)]

    res_succ = score_trajectory_all_methods(succ_traj, "place object", surrogate_vlm, num_prefixes=6, uniform_m=6)
    res_frz = score_trajectory_all_methods(frozen_traj, "place object", surrogate_vlm, num_prefixes=6, uniform_m=6)
    res_rev = score_trajectory_all_methods(rev_traj, "place object", surrogate_vlm, num_prefixes=6, uniform_m=6)
    res_emp = score_trajectory_all_methods(empty_traj, "place object", surrogate_vlm, num_prefixes=6, uniform_m=6)

    # U1: Algebraic invariants audit
    assert all(abs(x) < 1e-12 for x in res_frz["curves"]["ours_timearrow_raw"])
    assert abs(res_rev["final_scores"]["ours_timearrow_raw"] + res_succ["final_scores"]["ours_timearrow_raw"]) < 1e-12
    frz_voc_top = spearman_voc(res_frz["curves"]["topreward_official"], res_frz["prefix_lengths"])
    assert frz_voc_top > 0.99

    # U2: Intermediate reversed-undo prefix (1 <= t < T)
    L_mid = res_rev["prefix_lengths"][len(res_rev["prefix_lengths"]) // 2]
    assert L_mid < N
    u_pref = rev_traj[:L_mid]
    assert not np.array_equal(list(reversed(u_pref)), succ_traj[:L_mid])
    assert np.array_equal(list(reversed(u_pref)), succ_traj[N - L_mid : N])
    rev_voc_top = spearman_voc(res_rev["curves"]["topreward_official"][:-1], res_rev["prefix_lengths"][:-1])
    rev_voc_odd = spearman_voc(res_rev["curves"]["ours_timearrow_raw"][:-1], res_rev["prefix_lengths"][:-1])
    assert rev_voc_top > 0.5 and rev_voc_odd < -0.95

    # U3: Success vs Empty-hand separation
    assert res_succ["final_scores"]["ours_timearrow_raw"] > res_emp["final_scores"]["ours_timearrow_raw"] + 1.0
    assert abs(res_emp["final_scores"]["ours_timearrow_raw"]) < 1e-12

    # U4: Statistical utilities & n_mixed_groups
    assert abs(exact_mcnemar_two_sided(8, 0) - 0.0078125) < 1e-9
    assert abs(compute_auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) - 1.0) < 1e-12

    # U5: SAC P0-1 natural variable-length stride sampling (short 96-step success vs long 300-step fail!)
    raw_short_succ = [make_frame(i / 95.0, i / 95.0) for i in range(96)]
    raw_long_fail = [make_frame(0.0, i / 299.0) for i in range(300)]
    s_short = sample_natural_stride_frames(raw_short_succ, stride=16, min_frames=2, max_frames=28)
    s_long = sample_natural_stride_frames(raw_long_fail, stride=16, min_frames=2, max_frames=28)
    assert len(s_short) == 7 and len(s_long) == 20, f"U5 stride lengths unexpected: {len(s_short)} vs {len(s_long)}"
    sc_short = score_trajectory_all_methods(s_short, "place", surrogate_vlm, final_only=True)
    sc_long = score_trajectory_all_methods(s_long, "place", surrogate_vlm, final_only=True)
    # Length bias causes raw topreward_official to invert (long fail > short succ!), while R_odd gets it right!
    assert sc_long["final_scores"]["topreward_official"] > sc_short["final_scores"]["topreward_official"], (
        "U5 sanity: length bias should invert raw topreward on long fail vs short succ"
    )
    assert sc_short["final_scores"]["ours_timearrow_raw"] > sc_long["final_scores"]["ours_timearrow_raw"] + 1.0, (
        "U5 failed: R_odd should strictly prefer short true success over long empty fail"
    )

    # U6: SAC P0-2 Byte-Level BPE leading-space tokenizer mock (`"True"`=101 != `" True"`=201!)
    class _MockByteLevelBPETokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
            mapping = {
                "True": [101],
                "False": [102],
                "The answer is: True": [10, 11, 12, 13, 201],
                "The answer is: False": [10, 11, 12, 13, 202],
            }
            return mapping[text]

    mock_tok = _MockByteLevelBPETokenizer()
    t_id, f_id = extract_true_false_token_ids(mock_tok)
    assert t_id == 201 and f_id == 202, f"U6 failed: expected leading-space IDs (201, 202), got ({t_id}, {f_id})"

    print(
        "[UNIT_TEST PASS] "
        f"U1(frz_TOP={frz_voc_top:.2f}, R_odd=0.00) "
        f"U2(rev_t<T: TOP={rev_voc_top:+.2f} vs R_odd={rev_voc_odd:+.2f}) "
        f"U3(empty_margin={res_succ['final_scores']['ours_timearrow_raw'] - res_emp['final_scores']['ours_timearrow_raw']:.2f}) "
        f"U4(stats=OK) "
        f"U5(var_len={len(s_short)}f_succ_vs_{len(s_long)}f_fail: TOP_inverted, R_odd_fixed) "
        f"U6(leading_space_BPE_IDs={t_id}/{f_id})"
    )


# =============================================================================
# Strict FP32 Qwen3-VL / Qwen2.5-VL Verbatim TOPReward Scorer
# =============================================================================
class StrictFP32QwenTOPRewardScorer:
    """
    100% verbatim TOPReward (`topreward/clients/qwen.py`) implementation in strict `torch.float32`,
    using SAC P0-2 context-exact `ĠTrue` / `ĠFalse` token IDs and extracting both logits in 1 forward pass.
    """

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-8B-Instruct", device: str = "cuda", img_size: int = 224) -> None:
        import torch
        import torch.nn.functional as F
        from PIL import Image
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.F = F
        self.PILImage = Image
        self.model_id = str(model_id)
        self.device = torch.device(device)
        self.img_size = int(img_size)

        self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            torch_dtype=torch.float32,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(self.device).eval()

        for p in self.model.parameters():
            p.requires_grad_(False)
            assert p.dtype == torch.float32, f"Non-FP32 parameter detected: {p.dtype}"

        tok = self.processor.tokenizer
        self.true_token_id, self.false_token_id = extract_true_false_token_ids(tok)
        self.true_token_str = repr(tok.decode([self.true_token_id]))
        self.false_token_str = repr(tok.decode([self.false_token_id]))
        self.eos_token = tok.eos_token

    def _to_pil_resized(self, frame_hwc: np.ndarray):
        arr = np.asarray(frame_hwc, dtype=np.uint8)
        im = self.PILImage.fromarray(arr)
        if im.size != (self.img_size, self.img_size):
            im = im.resize((self.img_size, self.img_size), self.PILImage.BILINEAR)
        return im

    def score_clip(self, clip_frames: List[np.ndarray], instruction: str, fps: float = 2.0) -> Tuple[float, float]:
        """Exact verbatim `qwen.py` `add_chat_template=False` scoring -> `(log_p_true, log_p_false)`."""
        torch = self.torch
        F = self.F
        pil_frames = [self._to_pil_resized(f) for f in clip_frames]

        content = [
            {"type": "video", "video": pil_frames, "fps": fps},
            {"type": "text", "text": TOPREWARD_PROMPT_PREFIX},
        ]
        user_messages = [{"role": "user", "content": content}]
        prompt_chat = self.processor.apply_chat_template(
            user_messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        if self.eos_token is not None:
            prompt_chat = prompt_chat.split(self.eos_token)[0]

        instruction_suffix = TOPREWARD_SUFFIX_TMPL.format(instruction=instruction)
        full_text = f"{prompt_chat}{instruction_suffix}"

        inputs = self.processor(
            text=[full_text],
            videos=[pil_frames],
            padding=True,
            return_tensors="pt",
            do_sample_frames=False,
        )
        inputs = {
            k: (v.to(self.device, dtype=torch.float32) if torch.is_floating_point(v) else v.to(self.device))
            for k, v in inputs.items()
        }

        if "video_grid_thw" in inputs:
            t_grid = int(inputs["video_grid_thw"][0, 0].item())
            expected_t_grid = int(math.ceil(len(pil_frames) / 2.0))
            assert t_grid == expected_t_grid, (
                f"Video frames silently resampled! passed={len(pil_frames)} frames -> expected t_grid={expected_t_grid}, got {t_grid}"
            )

        last_tok = int(inputs["input_ids"][0, -1].item())
        assert last_tok == self.true_token_id, (
            f"Final token mismatch: expected {self.true_token_id} ({self.true_token_str}), got {last_tok}"
        )

        with torch.no_grad():
            outputs = self.model(**inputs, use_cache=False)
            pred_logits = outputs.logits[0, -2, :].to(torch.float32)
            log_probs = F.log_softmax(pred_logits, dim=-1)
            lp_true = float(log_probs[self.true_token_id].item())
            lp_false = float(log_probs[self.false_token_id].item())

        return lp_true, lp_false

    def run_preflight_smoke(self, max_frames: int = 28) -> Dict[str, Any]:
        """SAC P1-5 fix: Step 0 dummy forward at worst-case `max_frames` before any MuJoCo rollout."""
        torch = self.torch
        torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.perf_counter()
        rng = np.random.default_rng(0)
        dummy_frames = [rng.integers(0, 255, size=(self.img_size, self.img_size, 3), dtype=np.uint8) for _ in range(max_frames)]
        lp_t, lp_f = self.score_clip(dummy_frames, "pick up the black bowl and place it on the plate")
        torch.cuda.synchronize(self.device)
        peak_gib = float(torch.cuda.max_memory_allocated(self.device) / (1024 ** 3))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert peak_gib < 46.0, f"Peak VRAM too close to 48 GiB ceiling: {peak_gib:.2f} GiB"
        info = {
            "model_id": self.model_id,
            "runtime_dtype": "torch.float32",
            "true_token_id": self.true_token_id,
            "false_token_id": self.false_token_id,
            "true_token_str": self.true_token_str,
            "false_token_str": self.false_token_str,
            "dummy_max_frames": int(max_frames),
            "dummy_lp_true": round(lp_t, 4),
            "dummy_lp_false": round(lp_f, 4),
            "peak_vram_gib": round(peak_gib, 2),
            "forward_ms": round(dt_ms, 1),
        }
        print(f"[STEP0 VLM PREFLIGHT PASS] {info}", flush=True)
        return info


# =============================================================================
# Real 3D Trajectory Collectors (Natural Physical-Stride Variable Lengths)
# =============================================================================
def load_robomimic_can_demos(
    hdf5_path: str,
    n_demos: int = 10,
    stride: int = 10,
    max_frames: int = 24,
) -> List[Dict[str, Any]]:
    """Loads real 3D RoboMimic Can human demos preserving natural duration variance via fixed stride."""
    import h5py

    p = pathlib.Path(hdf5_path)
    if not p.exists():
        return []
    demos: List[Dict[str, Any]] = []
    with h5py.File(str(p), "r") as f:
        keys = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1]))[:n_demos]
        for k in keys:
            imgs = f["data"][k]["obs"]["agentview_image"][:]
            raw = [imgs[i] for i in range(len(imgs))]
            frames = sample_natural_stride_frames(raw, stride=stride, min_frames=4, max_frames=max_frames)
            demos.append(
                {
                    "id": f"robomimic_can_{k}",
                    "source": "robomimic_can_ph",
                    "instruction": "pick up the red coke can and place it into the matching bin",
                    "success": 1,
                    "steps": int(len(raw)),
                    "frames": frames,
                }
            )
    return demos


def _enforce_strict_fp32_policy(policy: Any, device: Any) -> None:
    """SAC FP32 forensic cast: parameters + floating buffers + disable internal bf16 autocast."""
    import torch

    if hasattr(policy, "config"):
        if hasattr(policy.config, "dtype"):
            policy.config.dtype = "float32"
        if hasattr(policy.config, "use_amp"):
            policy.config.use_amp = False
    if hasattr(policy, "model") and hasattr(policy.model, "config"):
        if hasattr(policy.model.config, "dtype"):
            policy.model.config.dtype = "float32"
    policy.to(device=device, dtype=torch.float32).eval()
    for p in policy.parameters():
        if p.is_floating_point() and p.dtype != torch.float32:
            p.data = p.data.to(dtype=torch.float32)
        p.requires_grad_(False)
        assert p.dtype == torch.float32, f"Non-FP32 VLA param: {p.dtype}"
    for b in policy.buffers():
        if b.is_floating_point() and b.dtype != torch.float32:
            b.data = b.data.to(dtype=torch.float32)


def run_cpu_vla_fp32_check() -> None:
    """0-GPU (`CUDA_VISIBLE_DEVICES=''`) SmolVLA FP32 parameter/buffer/forward matmul verification."""
    exp_d3_root = "/root/gpufree-data/vla_flow_tts/exp_d3_conformal"
    if exp_d3_root not in sys.path:
        sys.path.insert(0, exp_d3_root)
    import torch
    from smolvla_probe import SmolVLAProbeEngine

    eng = SmolVLAProbeEngine(model_path="/root/gpufree-data/vla_flow_tts/models/smolvla_libero", device="cpu")
    _enforce_strict_fp32_policy(eng.policy, torch.device("cpu"))
    if hasattr(eng.policy.config, "num_steps"):
        eng.policy.config.num_steps = 1
    if hasattr(eng.policy, "model") and hasattr(eng.policy.model, "config") and hasattr(eng.policy.model.config, "num_steps"):
        eng.policy.model.config.num_steps = 1
    rng = np.random.default_rng(0)
    a_img = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    w_img = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    s8 = np.zeros(8, dtype=np.float32)
    batch = eng._obs_to_batch(a_img, w_img, s8, "pick up the black bowl")
    with torch.no_grad():
        eng.policy.reset()
        act = eng.policy.select_action(batch)
    assert act.dtype == torch.float32, f"SmolVLA output dtype={act.dtype} != float32"
    print(f"[CPU_VLA_FP32_CHECK PASS] SmolVLA strict FP32 forward OK, action shape={tuple(act.shape)}, dtype={act.dtype}", flush=True)


def collect_libero_onpolicy_rollouts(
    suite_task_plan: List[Tuple[str, List[int]]],
    n_candidates_per_task: int = 4,
    frame_stride: int = 16,
    max_frames: int = 28,
    seed: int = 7,
    backbone: str = "smolvla",
) -> List[Dict[str, Any]]:
    """
    Collects real 3D LIBERO on-policy rollouts (strict FP32) preserving natural physical-step duration
    via `sample_natural_stride_frames(raw_frames, stride=frame_stride, max_frames=max_frames)`.
    """
    vla_cf_root = "/root/gpufree-data/vla_flow_tts/VLA-CF"
    exp_d3_root = "/root/gpufree-data/vla_flow_tts/exp_d3_conformal"
    os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(vla_cf_root, ".libero"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    for path_item in (vla_cf_root, exp_d3_root):
        if path_item not in sys.path:
            sys.path.insert(0, path_item)

    import torch

    orig_load = torch.load
    torch.load = lambda *a, **k: orig_load(*a, **{**k, "weights_only": False})  # type: ignore[assignment]

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from smolvla_probe import SmolVLAProbeEngine, quat2axisangle

    if backbone == "smolvla":
        engine = SmolVLAProbeEngine(
            model_path="/root/gpufree-data/vla_flow_tts/models/smolvla_libero",
            device="cuda",
        )
    elif backbone == "pi05":
        from pi05_probe import Pi05ProbeEngine

        engine = Pi05ProbeEngine(
            model_path="/root/gpufree-data/vla_flow_tts/models/pi05_libero_base",
            tokenizer_path="/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model",
            device="cuda",
        )
    else:
        raise ValueError(backbone)

    _enforce_strict_fp32_policy(engine.policy, engine.device)

    bdict = benchmark.get_benchmark_dict()
    rollouts: List[Dict[str, Any]] = []

    for sname, task_ids in suite_task_plan:
        suite = bdict[sname]()
        max_steps = SUITE_MAX_STEPS[sname]
        for tid in task_ids:
            task = suite.get_task(tid)
            inits = suite.get_task_init_states(tid)
            bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            env = OffScreenRenderEnv(
                bddl_file_name=str(bddl),
                camera_heights=LIBERO_ENV_RESOLUTION,
                camera_widths=LIBERO_ENV_RESOLUTION,
            )
            prompt = str(task.language)

            for cand_idx in range(n_candidates_per_task):
                ep_seed = stable_seed(sname, tid, 0, seed)
                env.seed(ep_seed)
                env.reset()
                obs = env.set_init_state(inits[0])
                for _ in range(10):
                    obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

                # Record every 1 physical step's agentview at fixed stride (no length squashing!)
                raw_frames: List[np.ndarray] = [np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()]
                q: List[np.ndarray] = []
                ci = 0
                done = False
                for step_i in range(max_steps):
                    if not q:
                        s8 = np.concatenate(
                            [
                                obs["robot0_eef_pos"],
                                quat2axisangle(obs["robot0_eef_quat"].copy()),
                                obs["robot0_gripper_qpos"],
                            ]
                        ).astype(np.float32)
                        a_img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
                        w_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
                        g = torch.Generator(device=engine.device).manual_seed(
                            stable_seed(backbone, sname, tid, cand_idx, ci, seed)
                        )
                        res = engine.infer_with_signals(
                            img_hwc=a_img,
                            wrist_hwc=w_img,
                            state_8=s8,
                            prompt=prompt,
                            episode_rng=g,
                            probe_rng=None,
                            prev_chunk=None,
                            replan_steps=10,
                            n_probe=0,
                            compute_vel1_probe=False,
                            compute_ode_probe=False,
                            keep_kv=False,
                        )
                        q = [res.actions[k].copy() for k in range(10)]
                        ci += 1
                    act = q.pop(0)
                    obs, _, done, _ = env.step(act.tolist())
                    raw_frames.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy())
                    if done:
                        break

                natural_frames = sample_natural_stride_frames(
                    raw_frames, stride=frame_stride, min_frames=2, max_frames=max_frames
                )
                rollouts.append(
                    {
                        "id": f"{backbone}_{sname}_t{tid}_c{cand_idx}",
                        "group_id": f"{backbone}_{sname}_t{tid}",
                        "backbone": backbone,
                        "source": f"libero_{backbone}",
                        "suite": sname,
                        "task_id": int(tid),
                        "cand_idx": int(cand_idx),
                        "instruction": prompt,
                        "success": int(bool(done)),
                        "steps": int(step_i + 1),
                        "n_frames": int(len(natural_frames)),
                        "frames": natural_frames,
                    }
                )
            env.close()

    del engine
    gc.collect()
    torch.cuda.empty_cache()
    return rollouts


def main() -> None:
    parser = argparse.ArgumentParser(description="W2-08 (TIME-ARROW) Pre-Registered Pilot (Strict FP32)")
    parser.add_argument("--unit_test", action="store_true", help="Run 0-GPU mathematical & SAC P0 unit tests")
    parser.add_argument("--cpu_vla_check", action="store_true", help="Run 0-GPU SmolVLA FP32 forward matmul verification")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--backbone", type=str, default="both", choices=["smolvla", "pi05", "both"])
    parser.add_argument(
        "--out_json",
        type=str,
        default="/root/gpufree-data/contrarian_2026/w208_time_arrow/results/p98_w208_timearrow_pilot.json",
    )
    parser.add_argument("--robomimic_hdf5", type=str, default="/root/gpufree-data/robomimic_data/can_ph_image_84.hdf5")
    parser.add_argument("--gate_a_tasks_per_suite", type=int, default=3)
    parser.add_argument("--part2_tasks_per_suite", type=int, default=10)
    parser.add_argument("--n_candidates", type=int, default=4)
    parser.add_argument("--frame_stride", type=int, default=16)
    parser.add_argument("--max_frames", type=int, default=28)
    parser.add_argument("--num_prefixes", type=int, default=6)
    parser.add_argument("--uniform_m", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    if args.cpu_vla_check:
        run_cpu_vla_fp32_check()
        return

    run_unit_tests()

    import torch

    t_start = time.perf_counter()
    out_path = pathlib.Path(args.out_json)

    report: Dict[str, Any] = {
        "experiment": "W2-08_TIME_ARROW_PreRegistered_Pilot",
        "vlm_model_id": args.model_id,
        "vla_backbone_mode": args.backbone,
        "runtime_dtype": "torch.float32",
        "config": vars(args),
        "step0_vlm_preflight": {},
        "gate_a": {"decision": "RUNNING"},
        "part2_closed_loop_bon": {},
        "verdict": "RUNNING",
    }
    save_json_utf8(out_path, report)

    # =========================================================================
    # STEP 0 (SAC P1-5 Fix): Preflight VLM Dummy Forward + VRAM Audit at t=0s!
    # =========================================================================
    print(f"=== STEP 0: VLM Preflight Smoke ({args.model_id}, FP32, max_frames={args.max_frames}) ===", flush=True)
    scorer = StrictFP32QwenTOPRewardScorer(model_id=args.model_id, device="cuda", img_size=224)
    preflight_info = scorer.run_preflight_smoke(max_frames=args.max_frames)
    report["step0_vlm_preflight"] = preflight_info
    save_json_utf8(out_path, report)
    # Release VLM during Step 1 MuJoCo rollout collection so VLA has full VRAM headroom
    del scorer
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STEP 1: Collect Natural Variable-Length Dual-Backbone Real 3D Rollouts
    # =========================================================================
    libero_rollouts: List[Dict[str, Any]] = []
    if args.backbone in ("smolvla", "both"):
        smol_plan = [
            ("libero_spatial", list(range(args.gate_a_tasks_per_suite))),
            ("libero_object", list(range(args.gate_a_tasks_per_suite))),
            ("libero_goal", list(range(args.gate_a_tasks_per_suite))),
            ("libero_10", list(range(args.gate_a_tasks_per_suite))),
        ]
        print("=== STEP 1A: Collecting Natural-Length LIBERO Rollouts (SmolVLA FP32, 4 suites) ===", flush=True)
        libero_rollouts.extend(
            collect_libero_onpolicy_rollouts(
                suite_task_plan=smol_plan,
                n_candidates_per_task=args.n_candidates,
                frame_stride=args.frame_stride,
                max_frames=args.max_frames,
                seed=args.seed,
                backbone="smolvla",
            )
        )
    if args.backbone in ("pi05", "both"):
        # Strong 3.3B Pi0.5 on harder non-saturated suites (libero_10 + libero_goal) per SAC P0-3
        pi05_plan = [
            ("libero_10", list(range(args.gate_a_tasks_per_suite))),
            ("libero_goal", list(range(args.gate_a_tasks_per_suite))),
        ]
        print("=== STEP 1B: Collecting Natural-Length LIBERO Rollouts (Pi0.5 3.3B FP32, libero_10 + goal) ===", flush=True)
        libero_rollouts.extend(
            collect_libero_onpolicy_rollouts(
                suite_task_plan=pi05_plan,
                n_candidates_per_task=args.n_candidates,
                frame_stride=args.frame_stride,
                max_frames=args.max_frames,
                seed=args.seed,
                backbone="pi05",
            )
        )

    succ_lens = [r["n_frames"] for r in libero_rollouts if r["success"] == 1]
    fail_lens = [r["n_frames"] for r in libero_rollouts if r["success"] == 0]
    print(
        f"[DATA] On-policy rollouts: {len(libero_rollouts)} eps ({len(succ_lens)} succ mean_frames="
        f"{np.mean(succ_lens) if succ_lens else 0:.1f}, {len(fail_lens)} fail mean_frames="
        f"{np.mean(fail_lens) if fail_lens else 0:.1f})",
        flush=True,
    )

    robo_demos = load_robomimic_can_demos(args.robomimic_hdf5, n_demos=8, stride=10, max_frames=24)
    print(f"[DATA] RoboMimic Can demos loaded: {len(robo_demos)} natural-length human trajectories", flush=True)

    # =========================================================================
    # STEP 2: Gate A Dual-Backbone Scoring & Non-Triviality Verification
    # =========================================================================
    print(f"=== STEP 2: Loading Strict FP32 VLM Scorer ({args.model_id}) ===", flush=True)
    scorer = StrictFP32QwenTOPRewardScorer(model_id=args.model_id, device="cuda", img_size=224)

    succ_pool = robo_demos[:8] + [r for r in libero_rollouts if r["success"] == 1][:8]
    fwd_vocs: Dict[str, List[float]] = {m: [] for m in ALL_METHODS}
    frz_vocs: Dict[str, List[float]] = {m: [] for m in ALL_METHODS}
    rev_prefix_vocs: Dict[str, List[float]] = {m: [] for m in ALL_METHODS}
    endpoint_antisym_max_err = 0.0
    frozen_odd_max_abs = 0.0

    for item in succ_pool:
        frs = item["frames"]
        instr = item["instruction"]
        res_f = score_trajectory_all_methods(frs, instr, scorer.score_clip, num_prefixes=args.num_prefixes, uniform_m=args.uniform_m)
        res_z = score_trajectory_all_methods([frs[0]] * len(frs), instr, scorer.score_clip, num_prefixes=args.num_prefixes, uniform_m=args.uniform_m)
        res_r = score_trajectory_all_methods(list(reversed(frs)), instr, scorer.score_clip, num_prefixes=args.num_prefixes, uniform_m=args.uniform_m)

        endpoint_antisym_max_err = max(
            endpoint_antisym_max_err,
            abs(res_r["final_scores"]["ours_timearrow_raw"] + res_f["final_scores"]["ours_timearrow_raw"]),
        )
        frozen_odd_max_abs = max(
            frozen_odd_max_abs,
            max(abs(x) for x in res_z["curves"]["ours_timearrow_raw"]),
        )

        for m in ALL_METHODS:
            fwd_vocs[m].append(spearman_voc(res_f["curves"][m], res_f["prefix_lengths"]))
            frz_vocs[m].append(spearman_voc(res_z["curves"][m], res_z["prefix_lengths"]))
            # SAC Redline 1: strictly intermediate prefixes 1 <= t < T ONLY (excluding t=T algebraic endpoint!)
            if len(res_r["prefix_lengths"]) >= 3:
                rev_prefix_vocs[m].append(spearman_voc(res_r["curves"][m][:-1], res_r["prefix_lengths"][:-1]))
            else:
                rev_prefix_vocs[m].append(spearman_voc(res_r["curves"][m], res_r["prefix_lengths"]))

    scored_libero: List[Dict[str, Any]] = []
    for r in libero_rollouts:
        sc = score_trajectory_all_methods(
            r["frames"],
            r["instruction"],
            scorer.score_clip,
            num_prefixes=args.num_prefixes,
            uniform_m=args.uniform_m,
            final_only=True,
        )
        rec = {k: v for k, v in r.items() if k != "frames"}
        rec["scores"] = sc
        scored_libero.append(rec)

    labels = [r["success"] for r in scored_libero]
    auroc_by_method = {
        m: round(compute_auroc([r["scores"]["final_scores"][m] for r in scored_libero], labels), 4)
        for m in ALL_METHODS
    }
    auroc_by_backbone: Dict[str, Dict[str, float]] = {}
    for bb in sorted({r["backbone"] for r in scored_libero}):
        sub = [r for r in scored_libero if r["backbone"] == bb]
        sub_y = [r["success"] for r in sub]
        auroc_by_backbone[bb] = {
            m: round(compute_auroc([r["scores"]["final_scores"][m] for r in sub], sub_y), 4)
            for m in ALL_METHODS
        }

    bon_gate_a = evaluate_bon_selection(scored_libero)
    bon_by_backbone = {
        bb: evaluate_bon_selection([r for r in scored_libero if r["backbone"] == bb])
        for bb in sorted({r["backbone"] for r in scored_libero})
    }

    mean_fwd_voc = {m: round(float(np.mean(fwd_vocs[m])), 4) for m in ALL_METHODS}
    mean_frz_voc = {m: round(float(np.mean(frz_vocs[m])), 4) for m in ALL_METHODS}
    mean_rev_voc = {m: round(float(np.mean(rev_prefix_vocs[m])), 4) for m in ALL_METHODS}

    # Gate A1 & A2 forensic comparisons (SAC P0-4: includes 0.5x EndpointOdd Pareto & closed-loop BoN4_SR!)
    top_frz = abs(mean_frz_voc["topreward_official"])
    top_rev = mean_rev_voc["topreward_official"]
    top_auc = auroc_by_method["topreward_official"]
    top_bon = bon_gate_a["methods"]["topreward_official"]["sr_pct"]

    best_1x_auc_m = max(VETO1_1X_METHODS, key=lambda m: auroc_by_method[m])
    best_1x_auc = auroc_by_method[best_1x_auc_m]
    best_1x_bon_m = bon_gate_a["best_1x_method"]
    best_1x_bon = bon_gate_a["methods"][best_1x_bon_m]["sr_pct"]

    best_full_odd_m = max(FULLVIDEO_ODD_METHODS, key=lambda m: auroc_by_method[m])
    best_full_odd_auc = auroc_by_method[best_full_odd_m]
    best_ep_odd_m = max(ENDPOINT_ODD_METHODS, key=lambda m: auroc_by_method[m])
    best_ep_odd_auc = auroc_by_method[best_ep_odd_m]

    best_odd_family_m = max(ALL_ODD_FAMILY_METHODS, key=lambda m: auroc_by_method[m])
    best_odd_family_auc = auroc_by_method[best_odd_family_m]
    best_odd_family_bon = bon_gate_a["methods"][best_odd_family_m]["sr_pct"]

    pareto_winner = (
        "endpoint_odd_2frame_0.5x"
        if (best_ep_odd_auc >= best_full_odd_auc - 0.02 and bon_gate_a["methods"][best_ep_odd_m]["sr_pct"] >= bon_gate_a["methods"][best_full_odd_m]["sr_pct"])
        else "full_video_odd_2x"
    )

    boot_vs_top = paired_bootstrap_auroc_diff(
        [r["scores"]["final_scores"][best_odd_family_m] for r in scored_libero],
        [r["scores"]["final_scores"]["topreward_official"] for r in scored_libero],
        labels,
    )
    boot_vs_1x = paired_bootstrap_auroc_diff(
        [r["scores"]["final_scores"][best_odd_family_m] for r in scored_libero],
        [r["scores"]["final_scores"][best_1x_auc_m] for r in scored_libero],
        labels,
    )

    report["gate_a"] = {
        "n_succ_control_trajs": len(succ_pool),
        "n_libero_onpolicy_trajs": len(scored_libero),
        "n_libero_succ": int(len(succ_lens)),
        "n_libero_fail": int(len(fail_lens)),
        "mean_frames_succ": round(float(np.mean(succ_lens)), 2) if succ_lens else 0.0,
        "mean_frames_fail": round(float(np.mean(fail_lens)), 2) if fail_lens else 0.0,
        "algebraic_invariants_audit": {
            "note": "Exact mathematical identities (NOT counted as empirical wins per SAC Redline 1)",
            "t_eq_T_antisym_max_err": float(endpoint_antisym_max_err),
            "frozen_R_odd_max_abs": float(frozen_odd_max_abs),
        },
        "mean_forward_success_voc": mean_fwd_voc,
        "mean_frozen_static_voc": mean_frz_voc,
        "mean_reversed_intermediate_prefix_voc": mean_rev_voc,
        "onpolicy_failure_auroc": auroc_by_method,
        "onpolicy_failure_auroc_by_backbone": auroc_by_backbone,
        "paired_bootstrap_best_odd_vs_topreward": boot_vs_top,
        "paired_bootstrap_best_odd_vs_best_1x": boot_vs_1x,
        "best_1x_auroc_method": best_1x_auc_m,
        "best_full_odd_method": best_full_odd_m,
        "best_endpoint_odd_method": best_ep_odd_m,
        "best_odd_family_method": best_odd_family_m,
        "full_video_vs_endpoint_odd_audit": {
            "auroc_diff_full_minus_ep2f": round(best_full_odd_auc - best_ep_odd_auc, 4),
            "rev_voc_diff_ep2f_minus_full": round(mean_rev_voc[best_ep_odd_m] - mean_rev_voc[best_full_odd_m], 4),
            "bon_sr_diff_full_minus_ep2f_pp": round(
                bon_gate_a["methods"][best_full_odd_m]["sr_pct"] - bon_gate_a["methods"][best_ep_odd_m]["sr_pct"], 2
            ),
            "pareto_winner": pareto_winner,
        },
        "closed_loop_bon_gate_a": bon_gate_a,
        "closed_loop_bon_by_backbone": bon_by_backbone,
        "episodes_libero": scored_libero,
    }

    for m in ALL_METHODS:
        print(
            f"[GATE_A] {m:28s} | FwdVOC={mean_fwd_voc[m]:+.3f} | FrzVOC={mean_frz_voc[m]:+.3f} | "
            f"RevPreVOC={mean_rev_voc[m]:+.3f} | AUROC={auroc_by_method[m]:.4f} | "
            f"BoN4_SR={bon_gate_a['methods'][m]['sr_pct']:5.1f}% (mixed={bon_gate_a['methods'][m]['mixed_sr_pct']:5.1f}%)",
            flush=True,
        )

    # Gate A1: Phenomenon Existence (Veto 2)
    if top_frz < 0.25 and top_rev <= -0.55 and top_auc >= 0.85:
        report["gate_a"]["decision"] = "STOP_GATE_A1_TOPREWARD_ROBUST"
        report["verdict"] = (
            f"EARLY_STOP_GATE_A1_VETO2 (TOPReward robust: Frz={top_frz:.3f}, RevPre={top_rev:.3f}, AUROC={top_auc:.4f})"
        )
        report["total_wall_s"] = round(time.perf_counter() - t_start, 2)
        save_json_utf8(out_path, report)
        print(f"[GATE A1 STOP] {report['verdict']}", flush=True)
        return

    # Gate A2 (SAC P0-4): Must beat TOPReward & 1x Veto-1 on offline AUROC/RevPre AND not decouple on closed-loop BoN4_SR!
    gain_vs_top = best_odd_family_auc - top_auc
    gain_vs_1x = best_odd_family_auc - best_1x_auc
    rev_sep_vs_1x = mean_rev_voc[best_1x_auc_m] - mean_rev_voc[best_odd_family_m]
    n_mixed = bon_gate_a["n_mixed_groups"]
    closed_loop_decoupled = bool(n_mixed >= 4 and (best_odd_family_bon < top_bon or best_odd_family_bon < best_1x_bon))

    if closed_loop_decoupled:
        report["gate_a"]["decision"] = "STOP_GATE_A2_CLOSED_LOOP_DECOUPLED"
        report["verdict"] = (
            f"EARLY_STOP_GATE_A2_VETO5 (Closed-loop BoN4_SR decoupled: {best_odd_family_m}={best_odd_family_bon}% "
            f"vs TOP={top_bon}%, best_1x={best_1x_bon_m}={best_1x_bon}%, n_mixed={n_mixed})"
        )
        report["total_wall_s"] = round(time.perf_counter() - t_start, 2)
        save_json_utf8(out_path, report)
        print(f"[GATE A2 STOP - VETO5] {report['verdict']}", flush=True)
        return

    if gain_vs_top < 0.05 or (gain_vs_1x < 0.04 and rev_sep_vs_1x < 0.15):
        report["gate_a"]["decision"] = "STOP_GATE_A2_VETO1_BEATS_OR_TIES"
        report["verdict"] = (
            f"EARLY_STOP_GATE_A2_VETO1 ({best_odd_family_m} AUROC={best_odd_family_auc:.4f} vs "
            f"TOP={top_auc:.4f} [{gain_vs_top:+.4f}], best_1x={best_1x_auc_m}={best_1x_auc:.4f} [{gain_vs_1x:+.4f}], "
            f"RevPreSep={rev_sep_vs_1x:+.3f}, pareto={pareto_winner})"
        )
        report["total_wall_s"] = round(time.perf_counter() - t_start, 2)
        save_json_utf8(out_path, report)
        print(f"[GATE A2 STOP - VETO1] {report['verdict']}", flush=True)
        return

    report["gate_a"]["decision"] = f"PASS_PROCEED_PART2 ({pareto_winner})"
    save_json_utf8(out_path, report)
    print(f"[GATE A PASS] pareto_winner={pareto_winner}; proceeding to Part 2 full closed-loop BoN validation!", flush=True)

    # =========================================================================
    # Part 2 (SAC Redline 3): Full Dual-Backbone Closed-Loop BoN Validation
    # =========================================================================
    del scorer
    gc.collect()
    torch.cuda.empty_cache()

    extra_rollouts: List[Dict[str, Any]] = []
    extra_tids = list(range(args.gate_a_tasks_per_suite, args.part2_tasks_per_suite))
    if extra_tids and args.backbone in ("smolvla", "both"):
        extra_rollouts.extend(
            collect_libero_onpolicy_rollouts(
                suite_task_plan=[(s, extra_tids) for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")],
                n_candidates_per_task=args.n_candidates,
                frame_stride=args.frame_stride,
                max_frames=args.max_frames,
                seed=args.seed,
                backbone="smolvla",
            )
        )
    if extra_tids and args.backbone in ("pi05", "both"):
        extra_rollouts.extend(
            collect_libero_onpolicy_rollouts(
                suite_task_plan=[(s, extra_tids) for s in ("libero_10", "libero_goal")],
                n_candidates_per_task=args.n_candidates,
                frame_stride=args.frame_stride,
                max_frames=args.max_frames,
                seed=args.seed,
                backbone="pi05",
            )
        )

    scorer = StrictFP32QwenTOPRewardScorer(model_id=args.model_id, device="cuda", img_size=224)
    scored_part2: List[Dict[str, Any]] = list(scored_libero)
    for r in extra_rollouts:
        sc = score_trajectory_all_methods(
            r["frames"],
            r["instruction"],
            scorer.score_clip,
            num_prefixes=args.num_prefixes,
            uniform_m=args.uniform_m,
            final_only=True,
        )
        rec = {k: v for k, v in r.items() if k != "frames"}
        rec["scores"] = sc
        scored_part2.append(rec)

    labels_p2 = [r["success"] for r in scored_part2]
    auroc_p2 = {
        m: round(compute_auroc([r["scores"]["final_scores"][m] for r in scored_part2], labels_p2), 4)
        for m in ALL_METHODS
    }
    bon_p2 = evaluate_bon_selection(scored_part2)
    bon_p2_by_bb = {
        bb: evaluate_bon_selection([r for r in scored_part2 if r["backbone"] == bb])
        for bb in sorted({r["backbone"] for r in scored_part2})
    }

    report["part2_closed_loop_bon"] = {
        "n_rollouts": len(scored_part2),
        "n_succ": int(sum(labels_p2)),
        "n_fail": int(len(labels_p2) - sum(labels_p2)),
        "onpolicy_failure_auroc": auroc_p2,
        "bon_selection": bon_p2,
        "bon_selection_by_backbone": bon_p2_by_bb,
        "episodes": scored_part2,
    }
    report["verdict"] = "COMPLETED_FULL_PILOT"
    report["total_wall_s"] = round(time.perf_counter() - t_start, 2)
    save_json_utf8(out_path, report)
    print(f"[COMPLETED] W2-08 TIME-ARROW full pilot saved to {out_path} ({report['total_wall_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
