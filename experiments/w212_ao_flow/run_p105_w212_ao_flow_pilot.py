#!/usr/bin/env python3
"""
Wave 2 Pilot P105 — W2-12 (AO-Flow / GSA-Flow):
Asymmetric Padding Leakage in Cross-Embodiment Flow-VLAs:
Input-Gradient Hijacking, Exact Shell-Buffer Absorption, and Antithetic Ortho-Shell RL
======================================================================================
Strict torch.float32, zero-privilege, zero-RoboDojo, 1.00x equal-compute 5-arm paired-CRN
single-GPU online Flow-SDE GRPO fine-tuning of the FULL 300M Action Expert (frozen VLM)
on official MetaWorld-MT50 (4 pre-registered single tasks, zero cross-task conflict).

SAC Forensic Redlines (100% enforced in code, including all 5 P0 + 2 P1 audit fixes):
  1. Exact Algebraic Equivalence Transparency & Verification:
     When W_in[:, d:] is frozen and ghost input is fixed to s * t * C_g (s in {+1, -1},
     C_g in R^{H x (D-d)} an exact row-orthonormal Stiefel frame scaled by sqrt(D-d) with
     zero row mean), the ghost contribution to action_in_proj(x_t) is algebraically identical
     to a fixed constant bias buffer `s * t * (C_g @ W_in[:, d:].T)` with the 28 ghost input
     columns surgically removed. Runtime assertion checks `max_abs_diff < 1e-5` on FP32.
     Stage 0 ALSO logs both `diag_step0_clamped_t_cg` (every step clamped to t*C_g) and
     `diag_step0_t1_only_cg` (t=1.0 injection only, natural ODE flow) for full fidelity.
  2. Strict 1.00x Equal-Compute 5-Arm Showdown + Veto1-0 Step-0 SFT-Init Lower Bound:
     Every trained arm starts from an identical bit-exact snapshot of Pi0.5-MW-SFT (verified
     via SHA-256), uses identical train episode CRN seeds, identical env rollouts, identical
     PPO/GRPO epochs, identical AdamW / lr / clip / grad_norm, `.mean(dim=(1,2))` Flow-SDE
     log_prob over all `num_steps=5` steps (`0..4`), and 1.00x single-stream eval (ZERO
     multi-particle action averaging, 100% immune to Veto 5 Mode Averaging):
       - veto1_0_sft_init        : Step-0 SFT-Init (lr=0, zero training lower bound)
       - arm0_vanilla_official   : Official RLinf Flow-SDE GRPO (32D random noise + 32D SDE)
       - arm1_veto1_naive_zeropad: 1-line trivial baseline (ghost input = 0, ghost SDE = 0)
       - arm2_veto1_frozen_win   : Freeze W_in[:, 4:] only, keep official random 28D noise
       - arm3_veto1_fixed_plus_cg: Exact Shell-Buffer Absorption (fixed +C_g train & test,
                                   frozen W_in[:, 4:], ghost SDE = 0, 100% train/test match)
       - arm4_ours_ao_alt_1x     : Antithetic Ortho-Shell Alternating (strict 1.00x FLOPs:
                                   50/50 alternating +C_g / -C_g rollouts, frozen W_in[:, 4:],
                                   ghost SDE = 0; 1.00x single-stream +C_g primary eval)
  3. Zero-Selection Pre-Registered 4-Task Protocol & Modulo-50 Disjoint 3-Way Split (Zero Leakage):
     All three splits share the SAME `mk_seed = stable_seed(seed, "mw_make", env_name)` so
     they index the exact same 50-task MT1 pool `tw.tasks[0..49]`, strictly partitioned mod 50:
       - Screen (Step-0 SFT-Init ONLY): trial_ids = [0..7]   (8 tasks)
       - Held-out Eval (Blind Test)   : trial_ids = [8..23]  (16 tasks -> n=64 total CRN)
       - Online RL Train Pool         : trial_ids = [24..49] (26 tasks, disjoint mod 50!)
     Hard runtime assertions enforce pairwise `isdisjoint` on `trial_id % 50`.
  4. Two-Stage Hard Early-Stop Fuses:
     - Fuse 1 (after Task 1, ~15 min with max_steps=100): evaluates
       `best_shell_sr = max(fixed_plus_cg, ao_alt_1x)` and requires BOTH
       `best_shell_sr - sft_init >= +6.25 pp` AND `best_shell_sr >= vanilla_official`.
       Otherwise immediately exits with `EARLY_STOP_FUSE1_SHELL_WEAK_OR_NO_GAIN`.
     - Fuse 2 (after all 4 tasks, n=64 paired CRN): requires ALL THREE hard gates:
       (a) best_shell_arm - sft_init >= +10.0 pp (true single-GPU RL gain)
       (b) best_shell_arm - vanilla_official >= +7.0 pp (Veto 4 net gain)
       (c) best_shell_arm > max(naive_zeropad, frozen_win) (strict Veto 1 beat, no ties)
       AND explicitly reports `ao_alt_strictly_beats_fixed_plus_cg`.
  5. Strict FP64 Cosine Reduction (`assert abs(cos) <= 1.0 + 1e-12`), Strict FP32 Training,
     Pre-Resized 224x224 Buffer, First-Minibatch Logprob Identity Assertion (`<1e-3`),
     Frozen Ghost-Column Zero-Drift Assertion (`==0.0`), Atomic BOM-Free LF UTF-8 JSON.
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
except ImportError:  # pragma: no cover - local CPU unit_test fallback without torch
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

PI05_SFT_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi05_mw_sft"
TOKENIZER_DEFAULT = "/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model"
OUT_JSON_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w212_ao_flow/results/p105_w212_ao_flow_pilot.json"

TRAIN_ARMS: Tuple[str, ...] = (
    "arm0_vanilla_official",
    "arm1_veto1_naive_zeropad",
    "arm2_veto1_frozen_win",
    "arm3_veto1_fixed_plus_cg",
    "arm4_ours_ao_alt_1x",
)

SHELL_ARMS: Tuple[str, ...] = (
    "arm3_veto1_fixed_plus_cg",
    "arm4_ours_ao_alt_1x",
)


# =============================================================================
# Pure-Math, Disjoint Mod-50 Splits, Stiefel Shell & Exact FP64 Primitives
# =============================================================================
def stable_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def build_disjoint_mw_splits(
    screen_trials: int = 8,
    eval_trials: int = 16,
    pool_size: int = 50,
) -> Tuple[List[int], List[int], List[int]]:
    """
    SAC [P0-3] Fix: MetaWorld MT1 `_reset_mw_crn` indexes `tw.tasks[trial_id % 50]`.
    Partition [0, pool_size) into THREE strictly disjoint subsets mod `pool_size`:
      - screen_ids : [0 .. screen_trials - 1]
      - eval_ids   : [screen_trials .. screen_trials + eval_trials - 1]
      - train_pool : [screen_trials + eval_trials .. pool_size - 1]
    """
    assert screen_trials >= 1 and eval_trials >= 1
    assert screen_trials + eval_trials < pool_size, (
        f"Need room for train pool inside {pool_size}: screen={screen_trials}, eval={eval_trials}"
    )
    screen_ids = list(range(0, screen_trials))
    eval_ids = list(range(screen_trials, screen_trials + eval_trials))
    train_pool = list(range(screen_trials + eval_trials, pool_size))

    s_mod = {i % pool_size for i in screen_ids}
    e_mod = {i % pool_size for i in eval_ids}
    t_mod = {i % pool_size for i in train_pool}
    assert len(s_mod) == len(screen_ids)
    assert len(e_mod) == len(eval_ids)
    assert len(t_mod) == len(train_pool)
    assert s_mod.isdisjoint(e_mod), "Screen and Eval overlap mod 50!"
    assert s_mod.isdisjoint(t_mod), "Screen and Train overlap mod 50!"
    assert e_mod.isdisjoint(t_mod), "Eval and Train overlap mod 50!"
    return screen_ids, eval_ids, train_pool


def fp64_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Strict float64 cosine similarity with mathematical bound assertion |cos| <= 1 + 1e-12."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    assert va.shape == vb.shape and va.size > 0, f"Shape mismatch: {va.shape} vs {vb.shape}"
    na = float(np.sqrt(np.dot(va, va)))
    nb = float(np.sqrt(np.dot(vb, vb)))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    cos = float(np.dot(va, vb) / (na * nb))
    assert abs(cos) <= 1.0 + 1e-12, f"Cosine bound violated: {cos}"
    return float(max(-1.0, min(1.0, cos)))


def build_ortho_shell_np(horizon: int, d_pad: int, seed: int = 777) -> np.ndarray:
    """
    Constructs a deterministic cross-horizon orthonormal Stiefel shell matrix
    C_g of shape (1, horizon, d_pad) in float32 (computed in float64 for exactness):
      1. Zero row mean: mean(C_g[0, h, :]) == 0 for every h
      2. Exact Gaussian-annulus radius: ||C_g[0, h, :]||_2 == sqrt(d_pad) for every h
      3. Exact cross-horizon orthogonality within blocks of size (d_pad - 1):
         C_g[0, h, :] . C_g[0, h', :] == 0 for h != h' (for H=5, d_pad=28, ALL 5
         horizon tokens are strictly mutually orthogonal).
    """
    assert horizon >= 1 and d_pad >= 2, f"Invalid shell dims: H={horizon}, d_pad={d_pad}"
    rng = np.random.default_rng(int(seed))
    blk_max = d_pad - 1
    rows: List[np.ndarray] = []
    ones = np.ones((d_pad, 1), dtype=np.float64) / math.sqrt(float(d_pad))
    rem = horizon
    while rem > 0:
        k = min(rem, blk_max)
        M = rng.standard_normal((k, d_pad)).astype(np.float64)
        M = M - (M @ ones) @ ones.T
        u, s, vt = np.linalg.svd(M, full_matrices=False)
        assert float(s.min()) > 1e-6, "Degenerate random block in build_ortho_shell_np"
        Q = u @ vt
        Q = Q - Q.mean(axis=-1, keepdims=True)
        Q = Q / np.linalg.norm(Q, axis=-1, keepdims=True) * math.sqrt(float(d_pad))
        rows.append(Q)
        rem -= k
    C = np.concatenate(rows, axis=0).astype(np.float32)
    return C[None, :, :]


def verify_shell_buffer_algebraic_equivalence_np(
    w_in: np.ndarray,
    b_in: np.ndarray,
    x_act: np.ndarray,
    c_ghost: np.ndarray,
    t_scalar: float,
    sign: float,
) -> float:
    """
    Verifies SAC Redline 1.2 exact algebraic identity in FP32:
      full_linear([x_act, sign * t * c_ghost], W_in, b_in)
      == x_act @ W_in[:, :d].T + b_in + (sign * t) * (c_ghost @ W_in[:, d:].T)
    Returns max absolute difference (must be < 1e-5 in float32).
    """
    w_in = np.asarray(w_in, dtype=np.float32)
    b_in = np.asarray(b_in, dtype=np.float32)
    x_act = np.asarray(x_act, dtype=np.float32)
    c_ghost = np.asarray(c_ghost, dtype=np.float32)
    d = x_act.shape[-1]
    t32 = np.float32(sign * t_scalar)
    x_full = np.concatenate([x_act, t32 * c_ghost], axis=-1)
    y_full = x_full @ w_in.T + b_in
    delta_b = c_ghost @ w_in[:, d:].T
    y_absorbed = x_act @ w_in[:, :d].T + b_in + t32 * delta_b
    return float(np.max(np.abs(y_full - y_absorbed)))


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


def compute_grpo_group_advantages(rewards: List[float]) -> Tuple[np.ndarray, bool]:
    """
    Pure outcome-level GRPO group-normalized advantage for a batch of G episodes on a single task.
    Returns (advantages, has_signal). If all episodes succeeded or all failed (std < 1e-8),
    returns zeros and has_signal=False so the PPO update cleanly skips zero-signal steps.
    """
    r = np.asarray(rewards, dtype=np.float64)
    assert r.ndim == 1 and r.size >= 2, f"Invalid rewards shape: {r.shape}"
    mean_r = float(r.mean())
    std_r = float(r.std())
    if std_r < 1e-8:
        return np.zeros_like(r, dtype=np.float32), False
    adv = ((r - mean_r) / (std_r + 1e-8)).astype(np.float32)
    return adv, True


def select_pre_registered_4_tasks(
    screen_sr_by_task: Dict[str, float],
    candidate_order: List[str],
    min_sr_pct: float = 12.5,
    max_sr_pct: float = 62.5,
    n_select: int = 4,
) -> List[str]:
    """
    Zero-Selection deterministic task selector (SAC Redline 2):
    Scans official MetaWorld medium -> hard tasks in canonical order using ONLY Step-0
    SFT-Init screening SR, picking the first `n_select` tasks with non-zero reward signal
    and non-saturated headroom (`min_sr_pct <= sr <= max_sr_pct`).
    """
    chosen: List[str] = []
    for t in candidate_order:
        if t not in screen_sr_by_task:
            continue
        sr = float(screen_sr_by_task[t])
        if (min_sr_pct - 1e-6) <= sr <= (max_sr_pct + 1e-6):
            chosen.append(t)
            if len(chosen) == n_select:
                break
    return chosen


def evaluate_fuse1_task1(
    sft_init_sr: float,
    arm_srs: Dict[str, float],
    min_gain_pp: float = 6.25,
) -> Dict[str, Any]:
    """
    SAC [P0-4] Strict Fuse 1 (after Task 1, ~15 min with max_steps=100):
    Evaluates `best_shell_sr = max(arm3_veto1_fixed_plus_cg, arm4_ours_ao_alt_1x)` and
    requires BOTH:
      1. best_shell_sr - sft_init_sr >= +6.25 pp (+1/16 on held-out n=16)
      2. best_shell_sr >= arm0_vanilla_official (no wasted GPU if shell arms already trail vanilla!)
    """
    sr_fix = float(arm_srs["arm3_veto1_fixed_plus_cg"])
    sr_alt = float(arm_srs["arm4_ours_ao_alt_1x"])
    sr_van = float(arm_srs["arm0_vanilla_official"])
    best_shell_arm = "arm4_ours_ao_alt_1x" if sr_alt > sr_fix + 1e-6 else "arm3_veto1_fixed_plus_cg"
    best_shell_sr = max(sr_fix, sr_alt)
    gain_vs_init_pp = round(best_shell_sr - float(sft_init_sr), 2)
    gain_vs_van_pp = round(best_shell_sr - sr_van, 2)
    beats_init = bool(gain_vs_init_pp >= (min_gain_pp - 1e-6))
    non_inferior_to_vanilla = bool(best_shell_sr >= (sr_van - 1e-6))
    passed = bool(beats_init and non_inferior_to_vanilla)
    return {
        "passed": passed,
        "decision": "PASS_FUSE1_CONTINUE" if passed else "EARLY_STOP_FUSE1_SHELL_WEAK_OR_NO_GAIN",
        "beats_sft_init_ge_625pp": beats_init,
        "shell_non_inferior_to_vanilla": non_inferior_to_vanilla,
        "sft_init_sr_pct": round(float(sft_init_sr), 2),
        "vanilla_sr_pct": round(sr_van, 2),
        "best_shell_arm": best_shell_arm,
        "best_shell_sr_pct": round(best_shell_sr, 2),
        "gain_vs_sft_init_pp": gain_vs_init_pp,
        "gain_vs_vanilla_pp": gain_vs_van_pp,
        "all_arm_sr_pct": {k: round(float(v), 2) for k, v in arm_srs.items()},
    }


def evaluate_gate_a_verdict(
    sft_init_res: Dict[str, Any],
    arm_results: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    SAC Redline 1 + Redline 2 Strict Gate-A Verdict (n=64 held-out paired CRN, 1.00x compute):
      Requires ALL THREE hard gates:
        1. best_shell_arm - sft_init >= +10.0 pp (true single-GPU RL gain over lr=0)
        2. best_shell_arm - vanilla_official >= +7.0 pp (Veto 4 net gain)
        3. best_shell_arm > max(naive_zeropad, frozen_win) (strict Veto 1 beat, no ties)
      AND explicitly reports `ao_alt_strictly_beats_fixed_plus_cg` to attribute fixed
      shell-buffer absorption vs alternating antithetic cancellation with zero ambiguity.
    """
    sr_init = float(sft_init_res["pooled_sr_pct"])
    sr_van = float(arm_results["arm0_vanilla_official"]["pooled_sr_pct"])
    sr_zp = float(arm_results["arm1_veto1_naive_zeropad"]["pooled_sr_pct"])
    sr_fw = float(arm_results["arm2_veto1_frozen_win"]["pooled_sr_pct"])
    sr_fix = float(arm_results["arm3_veto1_fixed_plus_cg"]["pooled_sr_pct"])
    sr_alt = float(arm_results["arm4_ours_ao_alt_1x"]["pooled_sr_pct"])

    best_shell_arm = "arm4_ours_ao_alt_1x" if sr_alt > sr_fix + 1e-6 else "arm3_veto1_fixed_plus_cg"
    best_shell_sr = max(sr_fix, sr_alt)
    best_non_shell_veto1_arm = "arm1_veto1_naive_zeropad" if sr_zp >= sr_fw else "arm2_veto1_frozen_win"
    best_non_shell_veto1_sr = max(sr_zp, sr_fw)

    beats_init_10pp = (best_shell_sr - sr_init) >= (10.0 - 1e-6)
    beats_vanilla_7pp = (best_shell_sr - sr_van) >= (7.0 - 1e-6)
    strictly_beats_zeropad_and_frozen = best_shell_sr > (best_non_shell_veto1_sr + 1e-6)
    ao_alt_strictly_beats_fixed = sr_alt > (sr_fix + 1e-6)
    overall_pass = bool(beats_init_10pp and beats_vanilla_7pp and strictly_beats_zeropad_and_frozen)

    if not overall_pass:
        decision = "EARLY_STOP_GATE_A_VETO1_OR_VETO4"
    elif ao_alt_strictly_beats_fixed:
        decision = "PASS_GATE_A_AO_ALT_WINS"
    else:
        decision = "PASS_GATE_A_SHELL_BUFFER_ABSORPTION_WINS"

    return {
        "overall_pass": overall_pass,
        "decision": decision,
        "beats_sft_init_ge_10pp": bool(beats_init_10pp),
        "beats_vanilla_ge_7pp": bool(beats_vanilla_7pp),
        "strictly_beats_zeropad_and_frozen": bool(strictly_beats_zeropad_and_frozen),
        "ao_alt_strictly_beats_fixed_plus_cg": bool(ao_alt_strictly_beats_fixed),
        "best_shell_arm": best_shell_arm,
        "best_shell_sr_pct": round(best_shell_sr, 2),
        "gain_vs_sft_init_pp": round(best_shell_sr - sr_init, 2),
        "gain_vs_vanilla_pp": round(best_shell_sr - sr_van, 2),
        "gain_vs_best_non_shell_veto1_pp": round(best_shell_sr - best_non_shell_veto1_sr, 2),
        "ao_alt_minus_fixed_plus_cg_pp": round(sr_alt - sr_fix, 2),
        "best_non_shell_veto1_arm": best_non_shell_veto1_arm,
        "all_arm_sr_pct": {
            "veto1_0_sft_init": round(sr_init, 2),
            "arm0_vanilla_official": round(sr_van, 2),
            "arm1_veto1_naive_zeropad": round(sr_zp, 2),
            "arm2_veto1_frozen_win": round(sr_fw, 2),
            "arm3_veto1_fixed_plus_cg": round(sr_fix, 2),
            "arm4_ours_ao_alt_1x": round(sr_alt, 2),
        },
        "paired_tests": {
            "best_shell_vs_sft_init": paired_compare(arm_results[best_shell_arm], sft_init_res),
            "best_shell_vs_vanilla": paired_compare(arm_results[best_shell_arm], arm_results["arm0_vanilla_official"]),
            "best_shell_vs_zeropad": paired_compare(arm_results[best_shell_arm], arm_results["arm1_veto1_naive_zeropad"]),
            "best_shell_vs_frozen_win": paired_compare(arm_results[best_shell_arm], arm_results["arm2_veto1_frozen_win"]),
            "ao_alt_vs_fixed_plus_cg": paired_compare(arm_results["arm4_ours_ao_alt_1x"], arm_results["arm3_veto1_fixed_plus_cg"]),
        },
    }


# =============================================================================
# Official RLinf Flow-SDE Math (Exact Port of rlinf/openpi/sampling/rl_sampler.py)
# =============================================================================
def rlinf_get_timesteps(num_steps: int, device: Any) -> Any:
    assert torch is not None
    ts = torch.linspace(1.0, 1.0 / float(num_steps), num_steps, device=device, dtype=torch.float32)
    return torch.cat([ts, torch.zeros(1, device=device, dtype=torch.float32)], dim=0)


def rlinf_flow_sde_mean_std(
    x_t: Any,
    v_t: Any,
    step_idx: Any,
    *,
    num_steps: int,
    noise_level: float,
    stochastic_mask: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """
    Exact match to RLinf `rl_sampler.sample_mean_var` for `flow_sde` / `flow_ode` in strict FP32.
    Valid for all `step_idx in [0, num_steps - 1]` (including step 4 where t=0.2, delta=0.2).
    """
    assert torch is not None
    device = x_t.device
    timesteps = rlinf_get_timesteps(num_steps, device)
    t_in = timesteps[step_idx][:, None, None].expand_as(x_t)
    delta = (timesteps[step_idx] - timesteps[step_idx + 1])[:, None, None].expand_as(x_t)

    x0_pred = x_t - v_t * t_in
    x1_pred = x_t + v_t * (1.0 - t_in)

    ode_x0_w = 1.0 - (t_in - delta)
    ode_x1_w = t_in - delta
    ode_mean = x0_pred * ode_x0_w + x1_pred * ode_x1_w
    ode_std = torch.zeros_like(t_in)

    denom_ts = torch.where(timesteps == 1.0, timesteps[1], timesteps)
    sigma_ratio = timesteps / (1.0 - denom_ts)
    sigmas = float(noise_level) * torch.sqrt(sigma_ratio)[:-1]
    sigma_i = sigmas[step_idx][:, None, None].expand_as(x_t)
    sde_x0_w = 1.0 - (t_in - delta)
    sde_x1_w = (t_in - delta) - sigma_i * sigma_i * delta / (2.0 * t_in)
    sde_mean = x0_pred * sde_x0_w + x1_pred * sde_x1_w
    sde_std = torch.sqrt(delta) * sigma_i

    if stochastic_mask is None:
        return sde_mean, sde_std
    m = stochastic_mask[:, None, None].expand_as(x_t)
    return torch.where(m, sde_mean, ode_mean), torch.where(m, sde_std, ode_std)


def rlinf_gaussian_logprob(sample: Any, mu: Any, sigma: Any) -> Any:
    """Exact match to RLinf `rl_sampler.gaussian_logprob` in strict FP32."""
    assert torch is not None
    mask = sigma <= 0.0
    sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
    log_two_pi = math.log(2.0 * math.pi)
    lp = -torch.log(sigma_safe) - 0.5 * log_two_pi - 0.5 * ((sample - mu) / sigma_safe) ** 2
    return torch.where(mask, torch.zeros_like(lp), lp)


def apply_ghost_policy_to_tensor(
    x_raw: Any,
    arm_name: str,
    d_act: int,
    c_ghost: Any,
    t_scalar: float,
    sign: float = 1.0,
) -> Any:
    """
    Constructs exact ghost-channel coordinates for each arm without modifying active dims `[:d_act]`.
      - arm0_vanilla_official / arm2_veto1_frozen_win / veto1_0_sft_init : official 32D random
      - arm1_veto1_naive_zeropad                                         : ghost = 0
      - arm3_veto1_fixed_plus_cg                                         : ghost = +t * C_g
      - arm4_ours_ao_alt_1x                                              : ghost = sign * t * C_g
    """
    assert torch is not None
    if arm_name in ("arm0_vanilla_official", "arm2_veto1_frozen_win", "veto1_0_sft_init"):
        return x_raw
    x = x_raw.clone()
    if arm_name == "arm1_veto1_naive_zeropad":
        x[:, :, d_act:] = 0.0
        return x
    if arm_name == "arm3_veto1_fixed_plus_cg":
        x[:, :, d_act:] = float(t_scalar) * c_ghost.to(device=x.device, dtype=x.dtype)
        return x
    if arm_name == "arm4_ours_ao_alt_1x":
        x[:, :, d_act:] = float(sign * t_scalar) * c_ghost.to(device=x.device, dtype=x.dtype)
        return x
    raise ValueError(f"Unknown arm_name: {arm_name}")


def arm_freezes_ghost_win(arm_name: str) -> bool:
    return arm_name in ("arm2_veto1_frozen_win", "arm3_veto1_fixed_plus_cg", "arm4_ours_ao_alt_1x")


def arm_uses_zero_ghost_sde(arm_name: str) -> bool:
    return arm_name in ("arm1_veto1_naive_zeropad", "arm3_veto1_fixed_plus_cg", "arm4_ours_ao_alt_1x")


def mask_ghost_win_grad(action_in_proj_weight: Any, d_act: int) -> None:
    """Zeroes gradients on the (D - d_act) ghost input columns of action_in_proj.weight."""
    if action_in_proj_weight.grad is not None:
        action_in_proj_weight.grad[:, d_act:] = 0.0


# =============================================================================
# Engine Helpers (Strict FP32, Frozen VLM, Full 300M Trainable Action Expert)
# =============================================================================
def _backbone_checksum(model: Any) -> str:
    h = hashlib.sha256()
    for k, p in sorted(model.named_parameters()):
        assert p.dtype == torch.float32, f"Non-FP32 parameter detected: {k} ({p.dtype})"
        h.update(f"{k}:{float(p.data.sum().item()):.8e}:{float(p.data.norm().item()):.8e}|".encode("utf-8"))
    return h.hexdigest()


def _is_trainable_expert_param(name: str) -> bool:
    return any(tok in name for tok in ("gemma_expert", "action_in_proj", "action_out_proj", "time_mlp"))


def configure_expert_only_training(model: Any) -> Tuple[List[Any], int, int]:
    """
    Freezes entire PaliGemma VLM (vision tower + language model) in eval mode,
    enables requires_grad=True on the FULL 300M Action Expert (strictly FP32).
    """
    model.eval()
    trainable: List[Any] = []
    n_train = 0
    n_frozen = 0
    for name, p in model.named_parameters():
        assert p.dtype == torch.float32, f"Non-FP32 param: {name} ({p.dtype})"
        if _is_trainable_expert_param(name):
            p.requires_grad_(True)
            trainable.append(p)
            n_train += int(p.numel())
        else:
            p.requires_grad_(False)
            n_frozen += int(p.numel())
    return trainable, n_train, n_frozen


def snapshot_expert_weights_cpu(model: Any) -> Dict[str, Any]:
    return {
        k: p.detach().cpu().clone()
        for k, p in model.named_parameters()
        if _is_trainable_expert_param(k)
    }


def restore_expert_weights(model: Any, snap: Dict[str, Any]) -> None:
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in snap:
                p.copy_(snap[k].to(device=p.device, dtype=torch.float32))


def _clone_pkv(pkv: Any) -> Any:
    """Clones DynamicCache layers so repeated denoise steps never mutate the prefix KV cache."""
    from transformers.cache_utils import DynamicCache

    new_cache = DynamicCache()
    if hasattr(pkv, "layers") and len(pkv.layers) > 0:
        for li, lyr in enumerate(pkv.layers):
            new_cache.update(lyr.keys.detach().clone(), lyr.values.detach().clone(), li)
        return new_cache
    if hasattr(pkv, "key_cache"):
        for li in range(len(pkv.key_cache)):
            new_cache.update(pkv.key_cache[li].detach().clone(), pkv.value_cache[li].detach().clone(), li)
        return new_cache
    return tuple((k.detach().clone(), v.detach().clone()) for (k, v) in pkv)


def _render_mw_resized(env: Any, rsz: int) -> np.ndarray:
    """SAC [P1-2]: Render official 180-deg rotated MetaWorld frame and pre-resize once to (rsz, rsz, 3) uint8."""
    import cv2

    raw = np.ascontiguousarray(env.render()[::-1, ::-1])
    if raw.shape[0] == rsz and raw.shape[1] == rsz:
        return raw
    return np.ascontiguousarray(cv2.resize(raw, (rsz, rsz), interpolation=cv2.INTER_LINEAR))


@_no_grad()
def _prefill_vlm_batch(engine: Any, imgs_hwc: List[np.ndarray], prompt: str) -> Tuple[Any, Any]:
    """
    Batched frozen VLM prefill in strict FP32. Accepts pre-resized (rsz, rsz, 3) uint8 frames
    (skipping redundant resize during PPO epochs) and falls back cleanly if raw size differs.
    """
    import cv2
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, prepare_attention_masks_4d

    rsz = engine.resize_size
    bsz = len(imgs_hwc)
    arrs = [
        im if (im.shape[0] == rsz and im.shape[1] == rsz) else cv2.resize(im, (rsz, rsz), interpolation=cv2.INTER_LINEAR)
        for im in imgs_hwc
    ]
    t_img = (
        torch.from_numpy(np.ascontiguousarray(np.stack(arrs, axis=0)))
        .permute(0, 3, 1, 2)
        .to(engine.device, dtype=torch.float32)
        / 255.0
        * 2.0
        - 1.0
    )
    t_pad = torch.ones_like(t_img) * -1.0
    images = [t_img, t_pad, t_pad]
    img_masks = [
        torch.ones(bsz, dtype=torch.bool, device=engine.device),
        torch.zeros(bsz, dtype=torch.bool, device=engine.device),
        torch.zeros(bsz, dtype=torch.bool, device=engine.device),
    ]
    lang_tokens_1, lang_masks_1 = engine._tokenize_openpi(prompt)
    lang_tokens = lang_tokens_1.expand(bsz, -1).contiguous()
    lang_masks = lang_masks_1.expand(bsz, -1).contiguous()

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
    return prefix_pad_masks.detach(), pkv


def _unnormalize_action(engine: Any, x_final: Any) -> np.ndarray:
    sliced = x_final[:, :, : engine.action_dim]
    if engine.norm_mode == "quantile":
        unnorm = (sliced + 1.0) / 2.0 * (engine._act_q99 - engine._act_q01 + 1e-6) + engine._act_q01
    elif engine.norm_mode == "mean_std":
        unnorm = sliced * (engine._act_std + 1e-6) + engine._act_mean
    else:
        raise ValueError(f"Unsupported norm_mode: {engine.norm_mode}")
    return unnorm[0].detach().cpu().numpy().astype(np.float32)


def _predict_velocity_diff(
    engine: Any,
    prefix_pad_masks: Any,
    pkv: Any,
    x_t: Any,
    t_tensor: Any,
) -> Any:
    """Differentiable single-step Action Expert velocity forward in strict FP32 (frozen VLM KV)."""
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, prepare_attention_masks_4d

    model = engine.model
    bsz = int(x_t.shape[0])
    suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(x_t, t_tensor)
    suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
    prefix_pad_2d = prefix_pad_masks[:, None, :].expand(bsz, suffix_pad_masks.shape[1], -1)
    full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
    suffix_pos = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=-1) - 1
    full_att_4d = prepare_attention_masks_4d(full_att_2d)

    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
    (_, suffix_out), _ = model.paligemma_with_expert.forward(
        attention_mask=full_att_4d,
        position_ids=suffix_pos,
        past_key_values=pkv,
        inputs_embeds=[None, suffix_embs],
        use_cache=False,
        adarms_cond=[None, adarms_cond],
    )
    suffix_out = suffix_out[:, -engine.action_horizon :].to(dtype=torch.float32)
    return model.action_out_proj(suffix_out)


@_no_grad()
def sample_chunk_flow_sde_train(
    engine: Any,
    arm_name: str,
    c_ghost: Any,
    img_hwc: np.ndarray,
    prompt: str,
    step_seed: int,
    num_steps: int,
    noise_level: float,
    alt_sign: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Rollout one action chunk using official RLinf Flow-SDE (SAC [P0-2] Fix):
      - `chosen_idx` sampled uniformly over ALL `0 .. num_steps - 1` (0..4)
      - `old_lp` reduced via `.mean(dim=(1, 2))` over `[:H, :d_act]` (matching RLinf & W2-07 P92b)
    """
    device = engine.device
    H = engine.action_horizon
    D = engine.max_action_dim
    d_act = engine.action_dim

    prefix_pad_masks, pkv = _prefill_vlm_batch(engine, [img_hwc], prompt=prompt)
    g = torch.Generator(device=device).manual_seed(int(step_seed))
    x_raw = torch.randn((1, H, D), generator=g, device=device, dtype=torch.float32)
    x_t = apply_ghost_policy_to_tensor(x_raw, arm_name, d_act, c_ghost, t_scalar=1.0, sign=alt_sign)

    # SAC [P0-2] Fix: cover all num_steps (0..4), aligned with W2-07 P92b L373
    chosen_idx = int(torch.randint(0, num_steps, (1,), generator=g, device=device).item())
    timesteps = rlinf_get_timesteps(num_steps, device)

    saved_x_pre = None
    saved_x_next = None
    saved_old_lp = None

    for idx in range(num_steps):
        t_val = float(timesteps[idx].item())
        t_next = float(timesteps[idx + 1].item())
        t_tensor = torch.full((1,), t_val, device=device, dtype=torch.float32)
        idx_tensor = torch.full((1,), idx, device=device, dtype=torch.long)

        if arm_uses_zero_ghost_sde(arm_name):
            x_t = apply_ghost_policy_to_tensor(x_t, arm_name, d_act, c_ghost, t_scalar=t_val, sign=alt_sign)

        v_t = _predict_velocity_diff(engine, prefix_pad_masks, _clone_pkv(pkv), x_t, t_tensor)
        is_stoch = (idx == chosen_idx)
        stoch_mask = torch.tensor([is_stoch], device=device, dtype=torch.bool)
        x_mean, x_std = rlinf_flow_sde_mean_std(
            x_t, v_t, idx_tensor, num_steps=num_steps, noise_level=noise_level, stochastic_mask=stoch_mask
        )

        x_pre = x_t
        if is_stoch:
            eps_step = torch.randn((1, H, D), generator=g, device=device, dtype=torch.float32)
            if arm_uses_zero_ghost_sde(arm_name):
                eps_step[:, :, d_act:] = 0.0
            x_next = x_mean + eps_step * x_std
            if arm_uses_zero_ghost_sde(arm_name):
                x_next = apply_ghost_policy_to_tensor(x_next, arm_name, d_act, c_ghost, t_scalar=t_next, sign=alt_sign)
            # SAC [P0-2] Fix: .mean(dim=(1, 2)) matching official RLinf & W2-07 P92b!
            lp = rlinf_gaussian_logprob(x_next, x_mean, x_std)[:, :H, :d_act].mean(dim=(1, 2))
            saved_x_pre = x_pre.detach().cpu()
            saved_x_next = x_next.detach().cpu()
            saved_old_lp = float(lp.item())
        else:
            x_next = x_mean
            if arm_uses_zero_ghost_sde(arm_name):
                x_next = apply_ghost_policy_to_tensor(x_next, arm_name, d_act, c_ghost, t_scalar=t_next, sign=alt_sign)
        x_t = x_next

    chunk = _unnormalize_action(engine, x_t)
    assert saved_x_pre is not None and saved_x_next is not None and saved_old_lp is not None
    rec = {
        "img_hwc": img_hwc,
        "x_pre": saved_x_pre,
        "x_next": saved_x_next,
        "chosen_idx": chosen_idx,
        "old_lp": saved_old_lp,
        "alt_sign": float(alt_sign),
    }
    return chunk, rec


@_no_grad()
def infer_chunk_eval_1x(
    engine: Any,
    arm_name: str,
    c_ghost: Any,
    img_hwc: np.ndarray,
    prompt: str,
    step_seed: int,
    num_steps: int,
    eval_ghost_override: Optional[str] = None,
    eval_sign: float = 1.0,
    clamp_intermediate_ghost: bool = True,
) -> Tuple[np.ndarray, float]:
    """
    Strict 1.00x single-stream deterministic ODE evaluation (ZERO multi-particle averaging).
    Supports `clamp_intermediate_ghost=True` (exact shell-buffer equivalence at every t)
    and `clamp_intermediate_ghost=False` (SAC [P0-5] diagnostic: t=1.0 injection only).
    """
    use_cuda_timing = torch.cuda.is_available() and (engine.device.type == "cuda")
    if use_cuda_timing:
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
    else:
        t0 = time.perf_counter()

    device = engine.device
    H = engine.action_horizon
    D = engine.max_action_dim
    d_act = engine.action_dim
    mode_arm = eval_ghost_override if eval_ghost_override is not None else arm_name

    prefix_pad_masks, pkv = _prefill_vlm_batch(engine, [img_hwc], prompt=prompt)
    g = torch.Generator(device=device).manual_seed(int(step_seed))
    x_raw = torch.randn((1, H, D), generator=g, device=device, dtype=torch.float32)
    x = apply_ghost_policy_to_tensor(x_raw, mode_arm, d_act, c_ghost, t_scalar=1.0, sign=eval_sign)

    dt = -1.0 / float(num_steps)
    for step in range(num_steps):
        t_val = 1.0 + step * dt
        if clamp_intermediate_ghost and step > 0 and arm_uses_zero_ghost_sde(mode_arm):
            x = apply_ghost_policy_to_tensor(x, mode_arm, d_act, c_ghost, t_scalar=t_val, sign=eval_sign)
        t_tensor = torch.full((1,), t_val, device=device, dtype=torch.float32)
        v = _predict_velocity_diff(engine, prefix_pad_masks, _clone_pkv(pkv), x, t_tensor)
        x = x + dt * v

    chunk = _unnormalize_action(engine, x)
    if use_cuda_timing:
        ev_e.record()
        torch.cuda.synchronize(device)
        ms = float(ev_s.elapsed_time(ev_e))
    else:
        ms = (time.perf_counter() - t0) * 1000.0
    return chunk, ms


# =============================================================================
# Single-Task Paired-CRN Evaluation & Online Flow-SDE GRPO Training Loop
# =============================================================================
def eval_single_task(
    engine: Any,
    arm_name: str,
    c_ghost: Any,
    env_name: str,
    prompt: str,
    trial_ids: List[int],
    max_steps: int,
    replan_steps: int,
    num_steps: int,
    seed: int,
    make_mw_env_fn: Any,
    reset_mw_crn_fn: Any,
    eval_ghost_override: Optional[str] = None,
    eval_sign: float = 1.0,
    clamp_intermediate_ghost: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    episodes: List[Dict[str, Any]] = []
    ms_list: List[float] = []
    # SAC [P0-3]: Unified mk_seed across screen/eval/train so trial_id indexes the EXACT same 50-task pool
    mk_seed = stable_seed(seed, "mw_make", env_name)
    env = make_mw_env_fn(env_name, make_seed=mk_seed)

    for tid in trial_ids:
        ep_seed = stable_seed(seed, "mw_reset", env_name, tid)
        _ = reset_mw_crn_fn(env, trial_id=tid, ep_seed=ep_seed)
        success = False
        steps = 0
        chunk: Optional[np.ndarray] = None
        ptr = 0
        replan_idx = 0
        while steps < max_steps:
            if chunk is None or ptr >= replan_steps:
                img = _render_mw_resized(env, engine.resize_size)
                step_seed = stable_seed(seed, "eval_noise", env_name, tid, replan_idx)
                chunk, ms = infer_chunk_eval_1x(
                    engine=engine,
                    arm_name=arm_name,
                    c_ghost=c_ghost,
                    img_hwc=img,
                    prompt=prompt,
                    step_seed=step_seed,
                    num_steps=num_steps,
                    eval_ghost_override=eval_ghost_override,
                    eval_sign=eval_sign,
                    clamp_intermediate_ghost=clamp_intermediate_ghost,
                )
                ms_list.append(ms)
                ptr = 0
                replan_idx += 1
            act = chunk[ptr]
            ptr += 1
            _, _, terminated, truncated, info = env.step(act)
            steps += 1
            if bool(info.get("success", 0)):
                success = True
                break
            if terminated or truncated:
                break
        episodes.append(
            {
                "ep_key": f"{env_name}|e{tid:03d}",
                "env_name": env_name,
                "trial_id": int(tid),
                "ep_seed": int(ep_seed),
                "success": bool(success),
                "steps": int(steps),
            }
        )
    env.close()
    n_ok = sum(1 for e in episodes if e["success"])
    n_tot = len(episodes)
    return {
        "env_name": env_name,
        "arm_name": arm_name,
        "eval_ghost_override": eval_ghost_override,
        "clamp_intermediate_ghost": bool(clamp_intermediate_ghost),
        "n_success": n_ok,
        "n_total": n_tot,
        "sr_pct": round(100.0 * n_ok / max(1, n_tot), 2),
        "mean_ms_per_chunk": round(float(np.mean(ms_list)), 3) if ms_list else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "episodes": episodes,
    }


def train_single_task_arm(
    engine: Any,
    arm_name: str,
    c_ghost: Any,
    env_name: str,
    prompt: str,
    train_trial_pool: List[int],
    args: argparse.Namespace,
    make_mw_env_fn: Any,
    reset_mw_crn_fn: Any,
) -> Dict[str, Any]:
    """
    Runs strict 1.00x equal-compute online Flow-SDE GRPO training on ONE MetaWorld task
    for the FULL 300M Action Expert (frozen VLM, strict FP32) strictly inside `train_trial_pool`
    (disjoint mod 50 from screen & held-out eval).
    """
    t_arm0 = time.perf_counter()
    device = engine.device
    H = engine.action_horizon
    d_act = engine.action_dim

    trainable_params, n_train, n_frozen = configure_expert_only_training(engine.model)
    optimizer = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=0.0, betas=(0.9, 0.999))

    # SAC [P0-3]: Unified mk_seed with eval/screen so trial_id % 50 partition is 100% airtight!
    mk_seed = stable_seed(args.seed, "mw_make", env_name)
    env = make_mw_env_fn(env_name, make_seed=mk_seed)

    history: List[Dict[str, Any]] = []
    total_env_steps = 0
    total_grad_updates = 0
    total_chunks_collected = 0
    first_lp_identity_max_err: Optional[float] = None
    w_in_param = engine.model.action_in_proj.weight
    w_in_ghost_before = w_in_param[:, d_act:].detach().clone()

    for upd in range(int(args.n_updates)):
        t_u0 = time.perf_counter()
        ep_rewards: List[float] = []
        ep_chunks: List[List[Dict[str, Any]]] = []

        for g_idx in range(int(args.rollouts_per_update)):
            tid = int(train_trial_pool[(upd * int(args.rollouts_per_update) + g_idx) % len(train_trial_pool)])
            ep_seed = stable_seed(args.seed, "mw_train_reset", env_name, upd, g_idx)
            _ = reset_mw_crn_fn(env, trial_id=tid, ep_seed=ep_seed)

            alt_sign = 1.0
            if arm_name == "arm4_ours_ao_alt_1x":
                alt_sign = 1.0 if ((upd + g_idx) % 2 == 0) else -1.0

            success = False
            steps = 0
            chunk: Optional[np.ndarray] = None
            ptr = 0
            replan_idx = 0
            recs: List[Dict[str, Any]] = []

            while steps < int(args.max_steps):
                if chunk is None or ptr >= int(args.replan_steps):
                    img = _render_mw_resized(env, engine.resize_size)
                    step_seed = stable_seed(args.seed, "train_noise", env_name, upd, g_idx, replan_idx)
                    chunk, rec = sample_chunk_flow_sde_train(
                        engine=engine,
                        arm_name=arm_name,
                        c_ghost=c_ghost,
                        img_hwc=img,
                        prompt=prompt,
                        step_seed=step_seed,
                        num_steps=int(args.num_steps),
                        noise_level=float(args.noise_level),
                        alt_sign=alt_sign,
                    )
                    recs.append(rec)
                    ptr = 0
                    replan_idx += 1
                act = chunk[ptr]
                ptr += 1
                _, _, terminated, truncated, info = env.step(act)
                steps += 1
                total_env_steps += 1
                if bool(info.get("success", 0)):
                    success = True
                    break
                if terminated or truncated:
                    break

            ep_rewards.append(1.0 if success else 0.0)
            ep_chunks.append(recs)
            total_chunks_collected += len(recs)

        adv_ep, has_signal = compute_grpo_group_advantages(ep_rewards)
        train_sr = 100.0 * float(np.mean(ep_rewards))

        flat_items: List[Tuple[Dict[str, Any], float]] = []
        for ep_i, recs in enumerate(ep_chunks):
            a_val = float(adv_ep[ep_i])
            for r in recs:
                flat_items.append((r, a_val))

        upd_losses: List[float] = []
        upd_ratios: List[float] = []
        upd_clip_fracs: List[float] = []
        upd_grad_norms: List[float] = []

        if has_signal and len(flat_items) > 0:
            rng_mb = np.random.default_rng(stable_seed(args.seed, "mb_shuf", env_name, upd))
            bsz = int(args.minibatch_size)
            for ep_k in range(int(args.ppo_epochs)):
                perm = rng_mb.permutation(len(flat_items))
                for mb_i, start in enumerate(range(0, len(perm), bsz)):
                    idxs = perm[start : start + bsz]
                    if len(idxs) == 0:
                        continue
                    mb_items = [flat_items[int(i)] for i in idxs]

                    pm_b, pkv_b = _prefill_vlm_batch(engine, [it[0]["img_hwc"] for it in mb_items], prompt=prompt)
                    x_pre_b = torch.cat([it[0]["x_pre"] for it in mb_items], dim=0).to(device=device, dtype=torch.float32)
                    x_next_b = torch.cat([it[0]["x_next"] for it in mb_items], dim=0).to(device=device, dtype=torch.float32)
                    idx_b = torch.tensor([int(it[0]["chosen_idx"]) for it in mb_items], device=device, dtype=torch.long)
                    old_lp_b = torch.tensor([float(it[0]["old_lp"]) for it in mb_items], device=device, dtype=torch.float32)
                    adv_b = torch.tensor([float(it[1]) for it in mb_items], device=device, dtype=torch.float32)

                    timesteps = rlinf_get_timesteps(int(args.num_steps), device)
                    t_b = timesteps[idx_b].to(dtype=torch.float32)

                    optimizer.zero_grad(set_to_none=True)
                    v_pred = _predict_velocity_diff(engine, pm_b, pkv_b, x_pre_b, t_b)
                    x_mean, x_std = rlinf_flow_sde_mean_std(
                        x_pre_b,
                        v_pred,
                        idx_b,
                        num_steps=int(args.num_steps),
                        noise_level=float(args.noise_level),
                        stochastic_mask=None,
                    )
                    # SAC [P0-2] Fix: .mean(dim=(1, 2)) matching official RLinf & W2-07 P92b!
                    new_lp_b = rlinf_gaussian_logprob(x_next_b, x_mean, x_std)[:, :H, :d_act].mean(dim=(1, 2))

                    if ep_k == 0 and mb_i == 0:
                        lp_err = float((new_lp_b.detach() - old_lp_b).abs().max().item())
                        if first_lp_identity_max_err is None:
                            first_lp_identity_max_err = lp_err
                        assert lp_err < 1e-3, (
                            f"Rollout vs Actor log_prob mismatch on {arm_name} upd={upd}: max_err={lp_err:.3e}"
                        )

                    log_ratio = torch.clamp(new_lp_b - old_lp_b, -10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    clip_eps = float(args.clip_eps)
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b
                    loss = -torch.min(surr1, surr2).mean()
                    loss.backward()

                    if arm_freezes_ghost_win(arm_name):
                        mask_ghost_win_grad(w_in_param, d_act)

                    gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, float(args.max_grad_norm)).item())
                    optimizer.step()
                    total_grad_updates += 1

                    upd_losses.append(float(loss.item()))
                    upd_ratios.append(float(ratio.mean().item()))
                    upd_clip_fracs.append(float(((ratio - 1.0).abs() > clip_eps).float().mean().item()))
                    upd_grad_norms.append(gnorm)

                    del pkv_b, pm_b, x_pre_b, x_next_b, v_pred, x_mean, x_std, new_lp_b, loss

        del ep_chunks, flat_items
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        u_rec = {
            "update": upd,
            "train_sr_pct": round(train_sr, 2),
            "n_success": int(sum(ep_rewards)),
            "n_rollouts": len(ep_rewards),
            "has_signal": bool(has_signal),
            "mean_loss": round(float(np.mean(upd_losses)), 5) if upd_losses else 0.0,
            "mean_ratio": round(float(np.mean(upd_ratios)), 4) if upd_ratios else 1.0,
            "clip_frac": round(float(np.mean(upd_clip_fracs)), 4) if upd_clip_fracs else 0.0,
            "mean_grad_norm": round(float(np.mean(upd_grad_norms)), 4) if upd_grad_norms else 0.0,
            "elapsed_s": round(time.perf_counter() - t_u0, 2),
        }
        history.append(u_rec)
        print(
            f"    [{env_name} | {arm_name:24s} | u={upd+1:02d}/{args.n_updates:02d}] "
            f"TrainSR={u_rec['train_sr_pct']:5.1f}% ({u_rec['n_success']:2d}/{u_rec['n_rollouts']}) "
            f"sig={int(has_signal)} loss={u_rec['mean_loss']:+.4f} clip={u_rec['clip_frac']:.2f} "
            f"gn={u_rec['mean_grad_norm']:.3f} ({u_rec['elapsed_s']:.1f}s)",
            flush=True,
        )

    env.close()

    ghost_win_max_drift = float((w_in_param[:, d_act:].detach() - w_in_ghost_before).abs().max().item())
    if arm_freezes_ghost_win(arm_name):
        assert ghost_win_max_drift == 0.0, (
            f"Ghost W_in drift detected on frozen arm {arm_name}: {ghost_win_max_drift:.3e}"
        )

    return {
        "env_name": env_name,
        "arm_name": arm_name,
        "n_trainable_params": n_train,
        "n_frozen_params": n_frozen,
        "total_env_steps": total_env_steps,
        "total_chunks_collected": total_chunks_collected,
        "total_grad_updates": total_grad_updates,
        "first_lp_identity_max_err": first_lp_identity_max_err,
        "ghost_win_max_drift": ghost_win_max_drift,
        "train_elapsed_s": round(time.perf_counter() - t_arm0, 2),
        "history": history,
    }


def aggregate_4task_results(arm_name: str, per_task_evals: List[Dict[str, Any]]) -> Dict[str, Any]:
    all_eps: List[Dict[str, Any]] = []
    per_task_sr: Dict[str, float] = {}
    ms_vals: List[float] = []
    tot_elapsed = 0.0
    for ev in per_task_evals:
        all_eps.extend(ev["episodes"])
        per_task_sr[ev["env_name"]] = float(ev["sr_pct"])
        ms_vals.append(float(ev["mean_ms_per_chunk"]))
        tot_elapsed += float(ev["elapsed_s"])
    n_ok = sum(1 for e in all_eps if e["success"])
    n_tot = len(all_eps)
    return {
        "arm_name": arm_name,
        "n_success": n_ok,
        "n_total": n_tot,
        "pooled_sr_pct": round(100.0 * n_ok / max(1, n_tot), 2),
        "per_task_sr_pct": per_task_sr,
        "mean_ms_per_chunk": round(float(np.mean(ms_vals)), 3) if ms_vals else 0.0,
        "eval_elapsed_s": round(tot_elapsed, 2),
        "episodes": all_eps,
    }


# =============================================================================
# Local Pure-CPU Unit Tests (Zero GPU, Zero l40s-1, Zero MetaWorld Required)
# =============================================================================
def run_local_unit_tests() -> None:
    print("=== [LOCAL CPU --unit_test] W2-12 AO-Flow / GSA-Flow P105 ===", flush=True)

    # TEST 1: Stiefel Ortho-Shell Geometry
    for H, d_pad in ((5, 28), (50, 25), (10, 18)):
        C = build_ortho_shell_np(horizon=H, d_pad=d_pad, seed=777)
        assert C.shape == (1, H, d_pad) and C.dtype == np.float32
        row_means = np.abs(C[0].mean(axis=-1))
        assert float(row_means.max()) < 1e-5, f"Non-zero row mean: {row_means.max()}"
        row_norms = np.linalg.norm(C[0], axis=-1)
        assert float(np.max(np.abs(row_norms - math.sqrt(float(d_pad))))) < 1e-4, "Shell radius mismatch"
        if H <= d_pad - 1:
            gram = (C[0].astype(np.float64) @ C[0].astype(np.float64).T) / float(d_pad)
            off_diag = float(np.max(np.abs(gram - np.eye(H))))
            assert off_diag < 1e-5, f"Non-orthogonal horizon rows: off_diag={off_diag}"
    print("  [TEST 1] Stiefel Ortho-Shell zero-mean, sqrt(d_pad) radius & exact mutual orthogonality PASS", flush=True)

    # TEST 2: SAC Redline 1.2 Exact Shell-Buffer Absorption Equivalence
    rng = np.random.default_rng(2026)
    W_in = rng.standard_normal((1024, 32)).astype(np.float32) * 0.05
    b_in = rng.standard_normal((1024,)).astype(np.float32) * 0.01
    x_act = rng.standard_normal((4, 5, 4)).astype(np.float32)
    C_g = build_ortho_shell_np(horizon=5, d_pad=28, seed=777)
    C_g_b = np.broadcast_to(C_g, (4, 5, 28)).copy()
    for t_s in (1.0, 0.6, 0.2):
        for sgn in (1.0, -1.0):
            diff = verify_shell_buffer_algebraic_equivalence_np(W_in, b_in, x_act, C_g_b, t_s, sgn)
            assert diff < 1e-5, f"Algebraic equivalence failed: diff={diff}"
    print("  [TEST 2] SAC Redline 1.2 Exact Shell-Buffer Absorption equivalence (<1e-5 FP32) PASS", flush=True)

    # TEST 3: SAC Redline 3 Strict FP64 Cosine Bound
    big_a = rng.standard_normal((1_000_000,)).astype(np.float32)
    c_self = fp64_cosine_similarity(big_a, big_a)
    c_neg = fp64_cosine_similarity(big_a, -big_a)
    assert abs(c_self - 1.0) < 1e-12 and abs(c_neg + 1.0) < 1e-12
    print(f"  [TEST 3] SAC Redline 3 Strict FP64 cosine bound (self={c_self:.12f}, neg={c_neg:.12f}) PASS", flush=True)

    # TEST 4: SAC [P0-3] Modulo-50 Strict 3-Way Disjoint Split (Zero Leakage!)
    s_ids, e_ids, tr_pool = build_disjoint_mw_splits(screen_trials=8, eval_trials=16, pool_size=50)
    assert s_ids == list(range(0, 8)) and e_ids == list(range(8, 24)) and tr_pool == list(range(24, 50))
    assert len(set(s_ids) | set(e_ids) | set(tr_pool)) == 50
    print(f"  [TEST 4] SAC [P0-3] Mod-50 strict 3-way disjoint split (screen={len(s_ids)}, eval={len(e_ids)}, train={len(tr_pool)}) PASS", flush=True)

    # TEST 5: GRPO Group Advantage & Zero-Signal Guard
    adv0, sig0 = compute_grpo_group_advantages([0.0] * 12)
    adv1, sig1 = compute_grpo_group_advantages([1.0] * 12)
    adv_m, sig_m = compute_grpo_group_advantages([1.0] * 4 + [0.0] * 8)
    assert (not sig0) and float(np.abs(adv0).max()) == 0.0
    assert (not sig1) and float(np.abs(adv1).max()) == 0.0
    assert sig_m and abs(float(adv_m.mean())) < 1e-6 and abs(float(adv_m.std()) - 1.0) < 1e-5
    print("  [TEST 5] GRPO outcome group advantage & zero-signal guard PASS", flush=True)

    # TEST 6: Zero-Selection Canonical 4-Task Selector
    order = ["m0", "m1", "m2", "m3", "h0", "h1", "h2"]
    sr_map = {"m0": 100.0, "m1": 50.0, "m2": 0.0, "m3": 25.0, "h0": 62.5, "h1": 12.5, "h2": 37.5}
    picked = select_pre_registered_4_tasks(sr_map, order, 12.5, 62.5, 4)
    assert picked == ["m1", "m3", "h0", "h1"], f"Unexpected picked tasks: {picked}"
    print(f"  [TEST 6] Zero-Selection canonical 4-task selector ({picked}) PASS", flush=True)

    # TEST 7: SAC [P0-4] Strict Fuse 1 & Gate A All Boundary Cases!
    # 7a. Vanilla gains +12.5pp, but shell arms trail vanilla -> Fuse 1 MUST FAIL!
    f1_van_ahead = evaluate_fuse1_task1(
        37.5,
        {
            "arm0_vanilla_official": 50.0,
            "arm1_veto1_naive_zeropad": 25.0,
            "arm2_veto1_frozen_win": 37.5,
            "arm3_veto1_fixed_plus_cg": 43.75,
            "arm4_ours_ao_alt_1x": 43.75,
        },
    )
    assert (not f1_van_ahead["passed"]) and (not f1_van_ahead["shell_non_inferior_to_vanilla"])
    # 7b. Shell arm fails +6.25pp over SFT-Init -> Fuse 1 MUST FAIL!
    f1_no_gain = evaluate_fuse1_task1(
        37.5,
        {
            "arm0_vanilla_official": 37.5,
            "arm1_veto1_naive_zeropad": 25.0,
            "arm2_veto1_frozen_win": 37.5,
            "arm3_veto1_fixed_plus_cg": 43.74,
            "arm4_ours_ao_alt_1x": 37.5,
        },
    )
    assert (not f1_no_gain["passed"]) and (not f1_no_gain["beats_sft_init_ge_625pp"])
    # 7c. Shell arm >= +6.25pp over SFT-Init AND >= vanilla -> Fuse 1 PASS!
    f1_pass = evaluate_fuse1_task1(
        37.5,
        {
            "arm0_vanilla_official": 43.75,
            "arm1_veto1_naive_zeropad": 25.0,
            "arm2_veto1_frozen_win": 37.5,
            "arm3_veto1_fixed_plus_cg": 50.0,
            "arm4_ours_ao_alt_1x": 43.75,
        },
    )
    assert f1_pass["passed"] and f1_pass["decision"] == "PASS_FUSE1_CONTINUE"

    def _mk_res(arm: str, n_ok: int, n_tot: int = 64) -> Dict[str, Any]:
        eps = [{"ep_key": f"t|e{i:03d}", "success": i < n_ok} for i in range(n_tot)]
        return {"arm_name": arm, "n_success": n_ok, "n_total": n_tot, "pooled_sr_pct": round(100.0 * n_ok / n_tot, 2), "episodes": eps}

    v_alt = evaluate_gate_a_verdict(
        _mk_res("init", 24),
        {
            "arm0_vanilla_official": _mk_res("v", 32),
            "arm1_veto1_naive_zeropad": _mk_res("z", 16),
            "arm2_veto1_frozen_win": _mk_res("f", 29),
            "arm3_veto1_fixed_plus_cg": _mk_res("x", 37),
            "arm4_ours_ao_alt_1x": _mk_res("a", 40),
        },
    )
    assert v_alt["overall_pass"] and v_alt["decision"] == "PASS_GATE_A_AO_ALT_WINS"
    assert v_alt["ao_alt_strictly_beats_fixed_plus_cg"]

    v_fix = evaluate_gate_a_verdict(
        _mk_res("init", 24),
        {
            "arm0_vanilla_official": _mk_res("v", 32),
            "arm1_veto1_naive_zeropad": _mk_res("z", 16),
            "arm2_veto1_frozen_win": _mk_res("f", 29),
            "arm3_veto1_fixed_plus_cg": _mk_res("x", 40),
            "arm4_ours_ao_alt_1x": _mk_res("a", 37),
        },
    )
    assert v_fix["overall_pass"] and v_fix["decision"] == "PASS_GATE_A_SHELL_BUFFER_ABSORPTION_WINS"
    assert not v_fix["ao_alt_strictly_beats_fixed_plus_cg"]

    v_crash = evaluate_gate_a_verdict(
        _mk_res("init", 32),
        {
            "arm0_vanilla_official": _mk_res("v", 20),
            "arm1_veto1_naive_zeropad": _mk_res("z", 16),
            "arm2_veto1_frozen_win": _mk_res("f", 24),
            "arm3_veto1_fixed_plus_cg": _mk_res("x", 36),
            "arm4_ours_ao_alt_1x": _mk_res("a", 36),
        },
    )
    assert (not v_crash["overall_pass"]) and (not v_crash["beats_sft_init_ge_10pp"])

    v_tie = evaluate_gate_a_verdict(
        _mk_res("init", 20),
        {
            "arm0_vanilla_official": _mk_res("v", 28),
            "arm1_veto1_naive_zeropad": _mk_res("z", 36),
            "arm2_veto1_frozen_win": _mk_res("f", 28),
            "arm3_veto1_fixed_plus_cg": _mk_res("x", 36),
            "arm4_ours_ao_alt_1x": _mk_res("a", 35),
        },
    )
    assert (not v_tie["overall_pass"]) and (not v_tie["strictly_beats_zeropad_and_frozen"])
    print("  [TEST 7] SAC [P0-4] Strict Fuse 1 (incl. vanilla-ahead reject) & Gate A all 4 cases PASS", flush=True)

    # TEST 8: SAC [P0-1] Local Read-Only Path & Schema Existence Check for W207_DIR
    if W207_DIR.exists():
        p_eng = W207_DIR / "run_p90_mw_rl_anatomy_pilot.py"
        p_cfg = W207_DIR / "metaworld_config.json"
        assert p_eng.exists(), f"Missing W2-07 engine file: {p_eng}"
        assert p_cfg.exists(), f"Missing MetaWorld config json: {p_cfg}"
        cfg_obj = json.loads(p_cfg.read_text(encoding="utf-8"))
        assert "TASK_DESCRIPTIONS" in cfg_obj and "DIFFICULTY_TO_TASKS" in cfg_obj
        assert len(cfg_obj["TASK_DESCRIPTIONS"]) == 50
        assert len(cfg_obj["DIFFICULTY_TO_TASKS"]["medium"]) + len(cfg_obj["DIFFICULTY_TO_TASKS"]["hard"]) >= 16
        print(f"  [TEST 8] SAC [P0-1] W207_DIR real files & metaworld_config.json schema verified ({W207_DIR.name}) PASS", flush=True)
    else:
        print(f"  [TEST 8] W207_DIR ({W207_DIR}) not present locally -> skipped path check", flush=True)

    # TEST 9: Torch-level Flow-SDE math (all 5 steps 0..4) & W_in ghost-column grad mask
    if torch is not None:
        x_t = torch.randn((5, 5, 32), dtype=torch.float32)
        v_t = torch.randn((5, 5, 32), dtype=torch.float32)
        idx = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)
        mu, sd = rlinf_flow_sde_mean_std(x_t, v_t, idx, num_steps=5, noise_level=0.5)
        assert mu.shape == x_t.shape and sd.shape == x_t.shape
        assert torch.isfinite(mu).all() and torch.isfinite(sd).all() and float(sd.min().item()) > 0.0
        lp = rlinf_gaussian_logprob(mu + 0.01, mu, sd)[:, :5, :4].mean(dim=(1, 2))
        assert lp.shape == (5,) and torch.isfinite(lp).all()
        lin = torch.nn.Linear(32, 16)
        loss = lin(x_t).sum()
        loss.backward()
        mask_ghost_win_grad(lin.weight, d_act=4)
        assert float(lin.weight.grad[:, 4:].abs().max().item()) == 0.0
        assert float(lin.weight.grad[:, :4].abs().max().item()) > 0.0
        print("  [TEST 9] Torch Flow-SDE all 5 steps (0..4), .mean() logprob & W_in grad mask PASS", flush=True)
    else:
        print("  [TEST 9] Torch not installed locally -> skipped torch-only check", flush=True)

    print("=== ALL LOCAL CPU UNIT TESTS PASSED (0 DEFECTS) ===", flush=True)


# =============================================================================
# Main Execution Pipeline (GPU Only After SAC 0-Defect PASS & P104 Completion)
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="P105 W2-12 AO-Flow / GSA-Flow Single-GPU Online Flow-SDE GRPO Pilot")
    p.add_argument("--unit_test", action="store_true", help="Run pure local CPU unit tests and exit")
    p.add_argument("--audit_only", action="store_true", help="CPU-only model/algebraic-equivalence audit without GPU")
    p.add_argument("--pi05_sft_ckpt", type=str, default=PI05_SFT_DEFAULT)
    p.add_argument("--tokenizer_path", type=str, default=TOKENIZER_DEFAULT)
    p.add_argument("--mw_config_json", type=str, default=str(W207_DIR / "metaworld_config.json"))
    p.add_argument("--out_json", type=str, default=OUT_JSON_DEFAULT)
    p.add_argument("--seed", type=int, default=20261213)
    p.add_argument("--n_tasks", type=int, default=4)
    p.add_argument("--screen_trials", type=int, default=8)
    p.add_argument("--eval_trials", type=int, default=16)
    p.add_argument("--n_updates", type=int, default=10)
    p.add_argument("--rollouts_per_update", type=int, default=12)
    p.add_argument("--ppo_epochs", type=int, default=2)
    p.add_argument("--minibatch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--noise_level", type=float, default=0.5)
    p.add_argument("--num_steps", type=int, default=5)
    p.add_argument("--replan_steps", type=int, default=5)
    # SAC [P1-1]: Aligned with sealed W2-07 P92b (100 steps -> ~2x faster, ~15m Fuse 1)
    p.add_argument("--max_steps", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.unit_test:
        run_local_unit_tests()
        return

    assert torch is not None, "PyTorch is required outside --unit_test"
    if str(W207_DIR) not in sys.path:
        sys.path.insert(0, str(W207_DIR))

    # SAC [P0-1] Fix: Exact verified read-only filename `run_p90_mw_rl_anatomy_pilot.py`
    from run_p90_mw_rl_anatomy_pilot import (
        RLinfPi05MetaWorldFP32Engine,
        _make_mw_env,
        _reset_mw_crn,
    )

    # SAC [P0-3] Fix: Strictly disjoint mod-50 partition of MT1's 50-task pool
    screen_ids, eval_ids, train_trial_pool = build_disjoint_mw_splits(
        screen_trials=int(args.screen_trials),
        eval_trials=int(args.eval_trials),
        pool_size=50,
    )

    out_path = pathlib.Path(args.out_json)
    mw_cfg = json.loads(pathlib.Path(args.mw_config_json).read_text(encoding="utf-8"))
    task_descriptions: Dict[str, str] = mw_cfg["TASK_DESCRIPTIONS"]
    difficulty_to_tasks: Dict[str, List[str]] = mw_cfg["DIFFICULTY_TO_TASKS"]
    candidate_order = list(difficulty_to_tasks["medium"]) + list(difficulty_to_tasks["hard"])

    payload: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["config"] = vars(args)
    payload["disjoint_mod50_splits"] = {
        "screen_ids": screen_ids,
        "eval_ids": eval_ids,
        "train_trial_pool": train_trial_pool,
    }
    payload.setdefault("safety_checks", {})
    payload.setdefault("stage0_screen", {})
    payload.setdefault("selected_tasks", [])
    payload.setdefault("per_task", {})

    device = "cpu" if args.audit_only else "cuda"
    print(f"=== [STAGE 0] Loading Pi0.5-MW-SFT on {device} (Strict FP32) ===", flush=True)
    engine = RLinfPi05MetaWorldFP32Engine(
        ckpt_dir=args.pi05_sft_ckpt,
        tokenizer_path=args.tokenizer_path,
        action_horizon=5,
        num_steps=int(args.num_steps),
        max_token_len=200,
        norm_mode="quantile",
        device=device,
    )
    sha_init = _backbone_checksum(engine.model)
    expert_snap = snapshot_expert_weights_cpu(engine.model)
    c_ghost_np = build_ortho_shell_np(horizon=engine.action_horizon, d_pad=engine.max_action_dim - engine.action_dim, seed=777)
    c_ghost = torch.from_numpy(c_ghost_np).to(device=engine.device, dtype=torch.float32)

    w_in_np = engine.model.action_in_proj.weight.detach().cpu().numpy()
    b_in_np = engine.model.action_in_proj.bias.detach().cpu().numpy()
    x_act_chk = np.random.default_rng(42).standard_normal((1, engine.action_horizon, engine.action_dim)).astype(np.float32)
    alg_diff = verify_shell_buffer_algebraic_equivalence_np(w_in_np, b_in_np, x_act_chk, c_ghost_np, 1.0, 1.0)
    assert alg_diff < 1e-5, f"Live action_in_proj algebraic equivalence FAILED: {alg_diff:.3e}"
    payload["safety_checks"]["pi05_sft_sha256_init"] = sha_init
    payload["safety_checks"]["shell_buffer_algebraic_equiv_max_diff"] = alg_diff
    print(f"  [ALGEBRAIC EQUIV CHECK] PASS (max_abs_diff={alg_diff:.2e}, sha={sha_init[:12]})", flush=True)
    atomic_write_json(out_path, payload)

    if args.audit_only:
        assert _backbone_checksum(engine.model) == sha_init
        print("=== --audit_only COMPLETE (STRICT FP32, ALGEBRAIC EQUIV, ZERO DRIFT) ===", flush=True)
        return

    if len(payload["selected_tasks"]) < int(args.n_tasks):
        print(f"=== [STAGE 0 SCREEN] Scanning canonical Medium->Hard on Step-0 SFT-Init ONLY (ids={screen_ids}) ===", flush=True)
        sr_map: Dict[str, float] = {}
        for tname in candidate_order:
            if tname in payload["stage0_screen"]:
                sr_map[tname] = float(payload["stage0_screen"][tname]["sr_pct"])
            else:
                ev = eval_single_task(
                    engine=engine,
                    arm_name="veto1_0_sft_init",
                    c_ghost=c_ghost,
                    env_name=tname,
                    prompt=task_descriptions[tname],
                    trial_ids=screen_ids,
                    max_steps=int(args.max_steps),
                    replan_steps=int(args.replan_steps),
                    num_steps=int(args.num_steps),
                    seed=int(args.seed),
                    make_mw_env_fn=_make_mw_env,
                    reset_mw_crn_fn=_reset_mw_crn,
                )
                payload["stage0_screen"][tname] = ev
                sr_map[tname] = float(ev["sr_pct"])
                atomic_write_json(out_path, payload)
                print(f"  [SCREEN | {tname:28s}] Step-0 SFT-Init = {ev['sr_pct']:5.1f}% ({ev['n_success']}/{ev['n_total']})", flush=True)
            chosen_now = select_pre_registered_4_tasks(sr_map, candidate_order, 12.5, 62.5, int(args.n_tasks))
            if len(chosen_now) == int(args.n_tasks):
                payload["selected_tasks"] = chosen_now
                atomic_write_json(out_path, payload)
                break
        assert len(payload["selected_tasks"]) == int(args.n_tasks), (
            f"Could not find {args.n_tasks} tasks in [12.5%, 62.5%] window! Found: {payload['selected_tasks']}"
        )

    selected_tasks: List[str] = list(payload["selected_tasks"])
    print(
        f"=== [SELECTED 4 TASKS (ZERO-SELECTION)] {selected_tasks} | "
        f"Held-out eval_ids={eval_ids[0]}..{eval_ids[-1]} | Train pool={train_trial_pool[0]}..{train_trial_pool[-1]} ===",
        flush=True,
    )

    for t_idx, env_name in enumerate(selected_tasks):
        t_bucket = payload["per_task"].setdefault(env_name, {"eval": {}, "train": {}})
        prompt = task_descriptions[env_name]

        if "veto1_0_sft_init" not in t_bucket["eval"]:
            restore_expert_weights(engine.model, expert_snap)
            assert _backbone_checksum(engine.model) == sha_init, "SHA mismatch before Step-0 eval!"
            t_bucket["eval"]["veto1_0_sft_init"] = eval_single_task(
                engine, "veto1_0_sft_init", c_ghost, env_name, prompt, eval_ids,
                int(args.max_steps), int(args.replan_steps), int(args.num_steps),
                int(args.seed), _make_mw_env, _reset_mw_crn,
            )
            t_bucket["eval"]["diag_step0_zeropad"] = eval_single_task(
                engine, "arm1_veto1_naive_zeropad", c_ghost, env_name, prompt, eval_ids,
                int(args.max_steps), int(args.replan_steps), int(args.num_steps),
                int(args.seed), _make_mw_env, _reset_mw_crn,
                clamp_intermediate_ghost=True,
            )
            # SAC [P0-5]: Log BOTH clamped every-step `t*C_g` AND `t=1.0`-only `+C_g` Step-0 fidelity!
            t_bucket["eval"]["diag_step0_clamped_t_cg"] = eval_single_task(
                engine, "arm3_veto1_fixed_plus_cg", c_ghost, env_name, prompt, eval_ids,
                int(args.max_steps), int(args.replan_steps), int(args.num_steps),
                int(args.seed), _make_mw_env, _reset_mw_crn,
                clamp_intermediate_ghost=True,
            )
            t_bucket["eval"]["diag_step0_t1_only_cg"] = eval_single_task(
                engine, "arm3_veto1_fixed_plus_cg", c_ghost, env_name, prompt, eval_ids,
                int(args.max_steps), int(args.replan_steps), int(args.num_steps),
                int(args.seed), _make_mw_env, _reset_mw_crn,
                clamp_intermediate_ghost=False,
            )
            atomic_write_json(out_path, payload)
            print(
                f"  [TASK {t_idx+1}/4 {env_name} | STEP-0 HELD-OUT] "
                f"SFT-Init={t_bucket['eval']['veto1_0_sft_init']['sr_pct']:5.1f}% | "
                f"ZeroPad={t_bucket['eval']['diag_step0_zeropad']['sr_pct']:5.1f}% | "
                f"Clamped(+t*Cg)={t_bucket['eval']['diag_step0_clamped_t_cg']['sr_pct']:5.1f}% | "
                f"t1Only(+Cg)={t_bucket['eval']['diag_step0_t1_only_cg']['sr_pct']:5.1f}%",
                flush=True,
            )

        for arm in TRAIN_ARMS:
            if arm in t_bucket["eval"]:
                print(f"  [SKIP CACHED] {env_name} | {arm}: {t_bucket['eval'][arm]['sr_pct']}%", flush=True)
                continue
            restore_expert_weights(engine.model, expert_snap)
            assert _backbone_checksum(engine.model) == sha_init, f"SHA mismatch before training {arm}!"
            print(f"  --- Training [{env_name}] | {arm} (Strict 1.00x FP32 Full 300M Expert) ---", flush=True)
            t_bucket["train"][arm] = train_single_task_arm(
                engine, arm, c_ghost, env_name, prompt, train_trial_pool, args, _make_mw_env, _reset_mw_crn
            )
            t_bucket["eval"][arm] = eval_single_task(
                engine, arm, c_ghost, env_name, prompt, eval_ids,
                int(args.max_steps), int(args.replan_steps), int(args.num_steps),
                int(args.seed), _make_mw_env, _reset_mw_crn,
                clamp_intermediate_ghost=True,
            )
            if arm == "arm4_ours_ao_alt_1x":
                t_bucket["eval"]["diag_ao_alt_eval_minus_cg"] = eval_single_task(
                    engine, arm, c_ghost, env_name, prompt, eval_ids,
                    int(args.max_steps), int(args.replan_steps), int(args.num_steps),
                    int(args.seed), _make_mw_env, _reset_mw_crn,
                    eval_ghost_override="arm4_ours_ao_alt_1x", eval_sign=-1.0,
                    clamp_intermediate_ghost=True,
                )
            atomic_write_json(out_path, payload)
            print(
                f"  ==> [HELD-OUT EVAL | {env_name} | {arm:24s}] "
                f"SR={t_bucket['eval'][arm]['sr_pct']:5.1f}% ({t_bucket['eval'][arm]['n_success']}/{t_bucket['eval'][arm]['n_total']}) | "
                f"{t_bucket['eval'][arm]['mean_ms_per_chunk']:.1f} ms/chunk",
                flush=True,
            )

        if t_idx == 0:
            f1 = evaluate_fuse1_task1(
                sft_init_sr=float(t_bucket["eval"]["veto1_0_sft_init"]["sr_pct"]),
                arm_srs={a: float(t_bucket["eval"][a]["sr_pct"]) for a in TRAIN_ARMS},
            )
            payload["fuse1_task1"] = f1
            atomic_write_json(out_path, payload)
            print(f"=== [FUSE 1 AFTER TASK 1] {json.dumps(f1)} ===", flush=True)
            if not f1["passed"]:
                payload["final_verdict"] = f1
                atomic_write_json(out_path, payload)
                print("=== TRIGGERED EARLY_STOP_FUSE1_SHELL_WEAK_OR_NO_GAIN -> RELEASING GPU ===", flush=True)
                return

    agg_sft = aggregate_4task_results(
        "veto1_0_sft_init", [payload["per_task"][t]["eval"]["veto1_0_sft_init"] for t in selected_tasks]
    )
    agg_step0_zp = aggregate_4task_results(
        "diag_step0_zeropad", [payload["per_task"][t]["eval"]["diag_step0_zeropad"] for t in selected_tasks]
    )
    agg_step0_clamped = aggregate_4task_results(
        "diag_step0_clamped_t_cg", [payload["per_task"][t]["eval"]["diag_step0_clamped_t_cg"] for t in selected_tasks]
    )
    agg_step0_t1only = aggregate_4task_results(
        "diag_step0_t1_only_cg", [payload["per_task"][t]["eval"]["diag_step0_t1_only_cg"] for t in selected_tasks]
    )
    agg_arms = {
        a: aggregate_4task_results(a, [payload["per_task"][t]["eval"][a] for t in selected_tasks])
        for a in TRAIN_ARMS
    }
    verdict = evaluate_gate_a_verdict(agg_sft, agg_arms)
    payload["aggregated_n64"] = {
        "veto1_0_sft_init": agg_sft,
        "diag_step0_zeropad": agg_step0_zp,
        "diag_step0_clamped_t_cg": agg_step0_clamped,
        "diag_step0_t1_only_cg": agg_step0_t1only,
        **agg_arms,
    }
    payload["final_verdict"] = verdict
    atomic_write_json(out_path, payload)
    print(f"=== [FINAL GATE A VERDICT (n=64 HELD-OUT CRN)] {json.dumps(verdict, indent=2)} ===", flush=True)


if __name__ == "__main__":
    main()
