#!/usr/bin/env python3
"""
Wave 2 Pilot P108 — W2-13 (ISO-SHELL SFT):
Time-Consistent Iso-Norm Conditional Transport Shell for Cross-Embodiment Flow-VLA SFT
======================================================================================
Strict torch.float32, zero-privilege, zero-RoboDojo, 1.00x equal-compute 5-arm paired-CRN
few-shot cross-embodiment SFT (Pi0.5-Base -> 4D MetaWorld, B=64 via 16 frames x 4 timesteps)
evaluating the Dual Noise-Scale Paradox & Time-Consistent Conditional Transport Shell Theorem.

SAC Forensic Redlines (100% enforced in code):
  1. Five Equal-Compute Arms (all starting from bit-exact Pi0.5-Base FP32 snapshot, verified
     by SHA-256 before every arm; identical CRN training stream of frames, timesteps t, and
     active-dim noise z_real; identical AdamW lr/betas/wd/clip; strict 1.00x single-stream ODE):
       - arm0_vanilla_32d             : Official openpi/lerobot default (32D N(0,I) noise, 32D MSE)
       - arm3_ours_isoshell_masked    : Ours (active 4D flow + ghost = t * C_g orthonormal sqrt(28)
                                        shell, frozen ghost W_in/W_out/b_out == 0.0 drift, 4D MSE;
                                        exact algebraic equivalence to first-layer time bias buffer;
                                        matches E[||x_t||^2] at t=1 AND zero gain distortion at t->0)
       - arm1_veto1a_masked_loss      : Veto-1A 1-line fix (32D N(0,I) input noise, 4D masked MSE)
       - arm2a_veto1b_zeropad_masked  : Veto-1B 2-line fix (ghost input = 0, frozen ghost cols/rows,
                                        4D masked MSE; suffers RMSNorm shell collapse at t->1)
       - arm2b_veto1c_rescaled_zeropad: Veto-1C Inverted-Dropout math control (ghost input = 0,
                                        active input scaled by sqrt(D/d)=sqrt(8) into action_in_proj,
                                        frozen ghost cols/rows, 4D masked MSE; restores t=1 variance
                                        but induces sqrt(8)x Action-Gain Distortion as t->0)
     Note on run order: arm0_vanilla_32d and arm3_ours_isoshell_masked execute FIRST so Fuse 1
     can abort early (~18 min) if learning fails or Ours trails Vanilla before running Veto-1 arms.
  2. Strict Few-Shot Zero-Leakage Data Protocol (Zero Privileged Observations):
       - 4 pre-registered MetaWorld tasks (no cherry-picking):
           door-open-v3, drawer-open-v3, pick-place-v3, basketball-v3
       - Disjoint modulo-50 partition under unified mk_seed per task:
           eval_ids  = [8..23]  (16 held-out blind trials/task -> n=64 paired CRN)
           train_ids = [24..49] (26 disjoint train trials/task; collect first 8 strict success==True
                                 demos/task = 32 demos total via official built-in MetaWorld scripted
                                 expert; ONLY 224x224 uint8 RGB + prompt + clipped 4D action stored;
                                 ZERO privileged state fed to Pi0.5-Base during train or eval)
       - Quantile normalization (q01, q99) computed STRICTLY on the 32 training demos only (0 leakage).
  3. Exact Algebraic & Second-Moment Shell Assertions + Strict FP64 Gradient Variance Audit:
       - Runtime assertion verifies `full_linear([x_act, t*C_g]) == linear_act(x_act) + t*delta_b`
         with max_abs_diff < 1e-5 in FP32.
       - Runtime assertion verifies frozen ghost slices have max_abs_drift == 0.0 after AdamW.
       - Step-0 gradient variance decomposition & FP64 cosine (`assert abs(cos) <= 1 + 1e-12`).
  4. Multi-Checkpoint Convergence Curve + Two-Stage Hard Early-Stop Fuses:
       - Held-out blind CRN eval (n=64) at steps = 200, 400, 600 (+ step=600 z_real=0 VLA-06 check).
       - Fuse 1 (after arm0 & arm3): requires max(van, ours) >= 15.0% AND best_sr(ours) >= best_sr(van).
       - Fuse 2 (step=600 primary verdict, zero checkpoint cherry-picking): requires ALL FOUR gates:
           (a) ours - vanilla_32d >= +10.0 pp
           (b) ours - veto1a_masked_loss >= +5.0 pp
           (c) ours - veto1b_zeropad_masked >= +5.0 pp
           (d) ours > veto1c_rescaled_zeropad (strict beat)
  5. Atomic BOM-Free Pure-LF UTF-8 JSON checkpointing after every arm.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pathlib
import random
import sys
import time
import warnings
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

PI05_BASE_DEFAULT = "/root/gpufree-data/vla_flow_tts/models/pi05_base"
TOKENIZER_DEFAULT = "/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model"
OUT_JSON_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w213_isoshell_sft/results/p108_w213_isoshell_sft_pilot.json"

PRE_REGISTERED_TASKS: Tuple[str, ...] = (
    "door-open-v3",
    "drawer-open-v3",
    "pick-place-v3",
    "basketball-v3",
)

# Run Vanilla and Ours FIRST so Fuse 1 can terminate early if Ours fails to beat Vanilla.
ARM_EXECUTION_ORDER: Tuple[str, ...] = (
    "arm0_vanilla_32d",
    "arm3_ours_isoshell_masked",
    "arm1_veto1a_masked_loss",
    "arm2a_veto1b_zeropad_masked",
    "arm2b_veto1c_rescaled_zeropad",
)

ALL_ARMS: Tuple[str, ...] = (
    "arm0_vanilla_32d",
    "arm1_veto1a_masked_loss",
    "arm2a_veto1b_zeropad_masked",
    "arm2b_veto1c_rescaled_zeropad",
    "arm3_ours_isoshell_masked",
)

EXTRA_HEAD_PREFIXES = ("value_head.", "noise_head.")
MW_CAM2_POS = [0.75, 0.075, 0.7]


# =============================================================================
# Pure-Math Primitives, Disjoint Mod-50 Splits, Stiefel Shell & Exact Verification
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
    MetaWorld MT1 indexes `tw.tasks[trial_id % 50]`.
    Partition [0, pool_size) into THREE strictly disjoint subsets mod `pool_size`:
      - reserved_screen_ids : [0 .. screen_trials - 1]
      - eval_ids            : [screen_trials .. screen_trials + eval_trials - 1] (blind test)
      - train_pool          : [screen_trials + eval_trials .. pool_size - 1]     (demo collection)
    """
    assert screen_trials >= 1 and eval_trials >= 1
    assert screen_trials + eval_trials < pool_size
    screen_ids = list(range(0, screen_trials))
    eval_ids = list(range(screen_trials, screen_trials + eval_trials))
    train_pool = list(range(screen_trials + eval_trials, pool_size))

    s_mod = {i % pool_size for i in screen_ids}
    e_mod = {i % pool_size for i in eval_ids}
    t_mod = {i % pool_size for i in train_pool}
    assert len(s_mod) == len(screen_ids)
    assert len(e_mod) == len(eval_ids)
    assert len(t_mod) == len(train_pool)
    assert s_mod.isdisjoint(e_mod) and s_mod.isdisjoint(t_mod) and e_mod.isdisjoint(t_mod)
    return screen_ids, eval_ids, train_pool


def fp64_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Strict float64 cosine similarity with mathematical bound assertion |cos| <= 1 + 1e-12."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    assert va.shape == vb.shape and va.size > 0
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
    C_g of shape (1, horizon, d_pad) in float32 (computed in float64):
      1. Zero row mean: mean(C_g[0, h, :]) == 0 for every h
      2. Exact Gaussian-annulus radius: ||C_g[0, h, :]||_2 == sqrt(d_pad) for every h
      3. Exact mutual orthogonality across horizon tokens within blocks of size (d_pad - 1).
    """
    assert horizon >= 1 and d_pad >= 2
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
        assert float(s.min()) > 1e-6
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
) -> float:
    """
    Verifies exact FP32 algebraic equivalence:
      full_linear([x_act, t * C_g], W_in, b_in)
      == x_act @ W_in[:, :d].T + b_in + t * (C_g @ W_in[:, d:].T)
    """
    w_in = np.asarray(w_in, dtype=np.float32)
    b_in = np.asarray(b_in, dtype=np.float32)
    x_act = np.asarray(x_act, dtype=np.float32)
    c_ghost = np.asarray(c_ghost, dtype=np.float32)
    d = x_act.shape[-1]
    t32 = np.float32(t_scalar)
    x_full = np.concatenate([x_act, t32 * c_ghost], axis=-1)
    y_full = x_full @ w_in.T + b_in
    delta_b = c_ghost @ w_in[:, d:].T
    y_absorbed = x_act @ w_in[:, :d].T + b_in + t32 * delta_b
    return float(np.max(np.abs(y_full - y_absorbed)))


def theoretical_second_moment_profiles(
    d_act: int = 4,
    d_total: int = 32,
    a_sq_norm: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    """
    Exact analytical conditional second moment E[||x_in(t)||_2^2 | a_1] along openpi flow path
    x_t = t * z + (1 - t) * [a_1, 0] for t in {0.0, 0.5, 1.0} (for a_1 with ||a_1||^2 = a_sq_norm).
      - Pretrained / Vanilla target : E[||x_t||^2] = t^2 * D + (1 - t)^2 * ||a_1||^2
      - ZeroPad (Veto-1B)           : t^2 * d + (1 - t)^2 * ||a_1||^2  (collapses D -> d at t=1)
      - Rescaled ZeroPad (Veto-1C)  : (D/d) * (t^2 * d + (1 - t)^2 * ||a_1||^2)
                                      = t^2 * D + (D/d) * (1 - t)^2 * ||a_1||^2  (D/d gain distortion at t=0!)
      - Iso-Shell (Ours, t * C_g)   : t^2 * d + (1 - t)^2 * ||a_1||^2 + t^2 * (D - d)
                                      = t^2 * D + (1 - t)^2 * ||a_1||^2  (EXACT match for ALL t in [0, 1]!)
    """
    d = float(d_act)
    D = float(d_total)
    out: Dict[str, Dict[str, float]] = {}
    for arm in ("pretrained_target", "zeropad", "rescaled_zeropad", "isoshell"):
        prof: Dict[str, float] = {}
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            if arm == "pretrained_target" or arm == "isoshell":
                val = (t**2) * D + ((1.0 - t) ** 2) * a_sq_norm
            elif arm == "zeropad":
                val = (t**2) * d + ((1.0 - t) ** 2) * a_sq_norm
            else:
                val = (D / d) * ((t**2) * d + ((1.0 - t) ** 2) * a_sq_norm)
            prof[f"t={t:.2f}"] = round(float(val), 6)
        out[arm] = prof
    return out


def compute_quantile_norm_stats_np(actions_nd: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Computes strictly train-only q01/q99 quantile normalization statistics (openpi standard).
    Guards against degenerate zero-range dims with min span 1e-3.
    """
    arr = np.asarray(actions_nd, dtype=np.float64)
    assert arr.ndim == 2 and arr.shape[0] >= 10, f"Invalid actions array: {arr.shape}"
    q01 = np.percentile(arr, 1.0, axis=0).astype(np.float32)
    q99 = np.percentile(arr, 99.0, axis=0).astype(np.float32)
    span = q99 - q01
    bad = span < 1e-3
    if np.any(bad):
        mid = 0.5 * (q01 + q99)
        q01 = np.where(bad, mid - 0.5, q01).astype(np.float32)
        q99 = np.where(bad, mid + 0.5, q99).astype(np.float32)
    payload = json.dumps({"q01": [round(float(x), 7) for x in q01], "q99": [round(float(x), 7) for x in q99]}).encode(
        "utf-8"
    )
    sha = hashlib.sha256(payload).hexdigest()
    return q01, q99, sha


def normalize_actions_quantile_np(actions: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    a = np.asarray(actions, dtype=np.float32)
    return (2.0 * (a - q01) / (q99 - q01 + 1e-6) - 1.0).astype(np.float32)


def unnormalize_actions_quantile_np(actions_norm: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    an = np.asarray(actions_norm, dtype=np.float32)
    return ((an + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01).astype(np.float32)


def sample_openpi_beta_time_np(
    n: int,
    rng: np.random.Generator,
    alpha: float = 1.5,
    beta: float = 1.0,
    s_max: float = 0.999,
) -> np.ndarray:
    """
    Exact match to openpi / lerobot PI05 `sample_time`:
      u ~ Beta(alpha=1.5, beta=1.0), t = u * 0.999 + 0.001 in [0.001, 1.0].
      (t=1 is pure noise z_0; t=0 is clean action a_1; skewed toward high noise t->1.)
    """
    u = rng.beta(float(alpha), float(beta), size=(int(n),)).astype(np.float64)
    t = u * float(s_max) + (1.0 - float(s_max))
    t = np.clip(t, 1.0 - float(s_max), 1.0).astype(np.float32)
    return t


def arm_freezes_ghost_weights(arm_name: str) -> bool:
    return arm_name in (
        "arm2a_veto1b_zeropad_masked",
        "arm2b_veto1c_rescaled_zeropad",
        "arm3_ours_isoshell_masked",
    )


def arm_uses_masked_loss(arm_name: str) -> bool:
    return arm_name != "arm0_vanilla_32d"


def arm_active_input_scale(arm_name: str, d_act: int, d_total: int) -> float:
    if arm_name == "arm2b_veto1c_rescaled_zeropad":
        return math.sqrt(float(d_total) / float(d_act))
    return 1.0


def build_arm_flow_inputs_np(
    arm_name: str,
    a_real: np.ndarray,
    z_real: np.ndarray,
    z_ghost: np.ndarray,
    t_vec: np.ndarray,
    c_ghost: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure-NumPy reference implementation of the 5-arm forward flow inputs (x_in, u_target)
    on openpi path x_t = t * z + (1 - t) * [a_1, 0], u_t = z - [a_1, 0].
      a_real  : (B, H, d_act)
      z_real  : (B, H, d_act)
      z_ghost : (B, H, d_pad)
      t_vec   : (B,) in [0.001, 1.0]
      c_ghost : (1, H, d_pad)
    Returns:
      x_in     : (B, H, D) fed to action_in_proj
      u_target : (B, H, D) velocity target (only [:d_act] used for masked-loss arms)
    """
    B, H, d_act = a_real.shape
    d_pad = z_ghost.shape[-1]
    D = d_act + d_pad
    t_b = t_vec[:, None, None].astype(np.float32)
    x_real = (t_b * z_real + (1.0 - t_b) * a_real).astype(np.float32)
    u_real = (z_real - a_real).astype(np.float32)

    scale = np.float32(arm_active_input_scale(arm_name, d_act, D))
    x_real_in = (scale * x_real).astype(np.float32)

    if arm_name in ("arm0_vanilla_32d", "arm1_veto1a_masked_loss"):
        x_ghost = (t_b * z_ghost).astype(np.float32)
        u_ghost = z_ghost.astype(np.float32)
    elif arm_name in ("arm2a_veto1b_zeropad_masked", "arm2b_veto1c_rescaled_zeropad"):
        x_ghost = np.zeros((B, H, d_pad), dtype=np.float32)
        u_ghost = np.zeros((B, H, d_pad), dtype=np.float32)
    elif arm_name == "arm3_ours_isoshell_masked":
        x_ghost = (t_b * np.broadcast_to(c_ghost, (B, H, d_pad))).astype(np.float32)
        u_ghost = np.zeros((B, H, d_pad), dtype=np.float32)
    else:
        raise ValueError(f"Unknown arm_name: {arm_name}")

    x_in = np.concatenate([x_real_in, x_ghost], axis=-1)
    u_target = np.concatenate([u_real, u_ghost], axis=-1)
    return x_in, u_target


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


def evaluate_fuse1_vanilla_vs_ours(
    van_ckpt_srs: Dict[int, float],
    ours_ckpt_srs: Dict[int, float],
    final_step: int,
    min_learning_sr_pct: float = 15.0,
    min_gain_vs_van_pp: float = 10.0,
) -> Dict[str, Any]:
    """
    SAC [P1-1] Strict Fuse 1 aligned with Fuse 2's first hard gate (runs right after
    arm0_vanilla_32d and arm3_ours_isoshell_masked finish at pre-registered `final_step`):
      1. Confirms Ours learns non-trivial 3D closed-loop SR: ours_final >= 15.0%
      2. Confirms Ours beats Vanilla by >= +10.0 pp at `final_step` (matching Fuse 2 gate 1),
         immediately aborting (~18 min) instead of wasting ~27 min on 3 Veto-1 arms when
         Fuse 2 is already mathematically guaranteed to fail.
    """
    van_final = float(van_ckpt_srs[final_step])
    ours_final = float(ours_ckpt_srs[final_step])
    van_best = max(float(v) for v in van_ckpt_srs.values())
    ours_best = max(float(v) for v in ours_ckpt_srs.values())
    delta_final = ours_final - van_final
    has_learning = ours_final >= (min_learning_sr_pct - 1e-6)
    beats_vanilla_10pp = delta_final >= (min_gain_vs_van_pp - 1e-6)
    passed = bool(has_learning and beats_vanilla_10pp)
    if not has_learning:
        decision = "EARLY_STOP_FUSE1_NO_LEARNING"
    elif not beats_vanilla_10pp:
        decision = "EARLY_STOP_FUSE1_GAIN_LT_10PP"
    else:
        decision = "PASS_FUSE1_CONTINUE_TO_VETO1_ARMS"
    return {
        "passed": passed,
        "decision": decision,
        "has_learning_ge_15pp": has_learning,
        "beats_vanilla_ge_10pp": beats_vanilla_10pp,
        "vanilla_final_sr_pct": round(van_final, 2),
        "ours_final_sr_pct": round(ours_final, 2),
        "vanilla_best_sr_pct": round(van_best, 2),
        "ours_best_sr_pct": round(ours_best, 2),
        "delta_final_pp": round(delta_final, 2),
        "delta_best_pp": round(ours_best - van_best, 2),
    }


def evaluate_fuse2_verdict(
    final_arm_results: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Strict SAC Tier-1 Gate-A / Fuse-2 Verdict at the PRE-REGISTERED final step (zero checkpoint
    cherry-picking, n=64 held-out paired CRN across 4 tasks, 1.00x single-stream ODE):
      Requires ALL FOUR hard gates simultaneously:
        (a) ours - vanilla_32d >= +10.0 pp            (Veto 4 strong net gain)
        (b) ours - veto1a_masked_loss >= +5.0 pp      (input-side ghost gradient variance matters)
        (c) ours - veto1b_zeropad_masked >= +5.0 pp   (iso-norm shell beats 2-line zero-padding)
        (d) ours > veto1c_rescaled_zeropad            (strict beat over Inverted-Dropout sqrt(8)x)
    """
    sr_van = float(final_arm_results["arm0_vanilla_32d"]["pooled_sr_pct"])
    sr_v1a = float(final_arm_results["arm1_veto1a_masked_loss"]["pooled_sr_pct"])
    sr_v1b = float(final_arm_results["arm2a_veto1b_zeropad_masked"]["pooled_sr_pct"])
    sr_v1c = float(final_arm_results["arm2b_veto1c_rescaled_zeropad"]["pooled_sr_pct"])
    sr_ours = float(final_arm_results["arm3_ours_isoshell_masked"]["pooled_sr_pct"])

    d_van = round(sr_ours - sr_van, 2)
    d_v1a = round(sr_ours - sr_v1a, 2)
    d_v1b = round(sr_ours - sr_v1b, 2)
    d_v1c = round(sr_ours - sr_v1c, 2)

    g_van = (sr_ours - sr_van) >= (10.0 - 1e-6)
    g_v1a = (sr_ours - sr_v1a) >= (5.0 - 1e-6)
    g_v1b = (sr_ours - sr_v1b) >= (5.0 - 1e-6)
    g_v1c = sr_ours > (sr_v1c + 1e-6)
    overall_pass = bool(g_van and g_v1a and g_v1b and g_v1c)

    if overall_pass:
        decision = "PASS_TIER1_APPROVE_TIER2"
    elif not g_v1b:
        decision = "EARLY_STOP_VETO1_ZEROPAD_MATCHES"
    elif not g_v1c:
        decision = "EARLY_STOP_VETO1_RESCALED_MATCHES"
    elif not g_v1a:
        decision = "EARLY_STOP_VETO1_MASKED_LOSS_MATCHES"
    else:
        decision = "EARLY_STOP_VETO4_GAIN_LT_10PP"

    return {
        "overall_pass": overall_pass,
        "decision": decision,
        "gates": {
            "beats_vanilla_ge_10pp": bool(g_van),
            "beats_masked_loss_ge_5pp": bool(g_v1a),
            "beats_zeropad_ge_5pp": bool(g_v1b),
            "strictly_beats_rescaled_zeropad": bool(g_v1c),
        },
        "deltas_pp": {
            "ours_minus_vanilla": d_van,
            "ours_minus_veto1a_masked_loss": d_v1a,
            "ours_minus_veto1b_zeropad": d_v1b,
            "ours_minus_veto1c_rescaled_zeropad": d_v1c,
        },
        "all_arm_sr_pct": {
            "arm0_vanilla_32d": round(sr_van, 2),
            "arm1_veto1a_masked_loss": round(sr_v1a, 2),
            "arm2a_veto1b_zeropad_masked": round(sr_v1b, 2),
            "arm2b_veto1c_rescaled_zeropad": round(sr_v1c, 2),
            "arm3_ours_isoshell_masked": round(sr_ours, 2),
        },
        "paired_tests": {
            "ours_vs_vanilla": paired_compare(
                final_arm_results["arm3_ours_isoshell_masked"], final_arm_results["arm0_vanilla_32d"]
            ),
            "ours_vs_veto1a_masked_loss": paired_compare(
                final_arm_results["arm3_ours_isoshell_masked"], final_arm_results["arm1_veto1a_masked_loss"]
            ),
            "ours_vs_veto1b_zeropad": paired_compare(
                final_arm_results["arm3_ours_isoshell_masked"], final_arm_results["arm2a_veto1b_zeropad_masked"]
            ),
            "ours_vs_veto1c_rescaled_zeropad": paired_compare(
                final_arm_results["arm3_ours_isoshell_masked"], final_arm_results["arm2b_veto1c_rescaled_zeropad"]
            ),
        },
    }


# =============================================================================
# Standalone Strict FP32 Pi0.5-Base Engine (Streaming Low-RAM Loader, Zero-Leakage Norm)
# =============================================================================
def _current_rss_mb() -> float:
    """Best-effort current process RSS in MiB (Linux /proc/self/status or resource fallback)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(float(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    try:
        import resource

        return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 1)
    except Exception:
        return -1.0


class Pi05BaseMetaWorldFP32Engine:
    """
    Standalone strict FP32 engine for official cross-embodiment `Pi0.5-Base` (32D).
    Uses streaming per-tensor `safetensors.safe_open` directly into GPU parameters so CPU RAM
    never holds duplicate 14GB FP32 copies (fixes container cgroup OOM rc=137).
    Accepts train-only q01/q99 statistics computed strictly from collected few-shot demos.
    """

    def __init__(
        self,
        ckpt_dir: str,
        tokenizer_path: str,
        act_q01: np.ndarray,
        act_q99: np.ndarray,
        resize_size: int = 224,
        action_horizon: int = 5,
        num_steps: int = 5,
        max_token_len: int = 200,
        device: str = "cuda",
    ) -> None:
        import sentencepiece as spm
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from safetensors import safe_open

        assert torch is not None
        self.ckpt_dir = pathlib.Path(ckpt_dir)
        self.resize_size = int(resize_size)
        self.action_horizon = int(action_horizon)
        self.num_steps = int(num_steps)
        self.max_token_len = int(max_token_len)
        self.device = torch.device(device)
        self.action_dim = 4
        self.max_action_dim = 32

        cfg = PI05Policy.config_class.from_pretrained(str(self.ckpt_dir))
        cfg.device = str(self.device)
        cfg.dtype = "float32"
        cfg.chunk_size = self.action_horizon
        cfg.n_action_steps = self.action_horizon
        try:
            with torch.device(self.device):
                self.policy = PI05Policy(cfg)
        except Exception:
            self.policy = PI05Policy(cfg)
        self.policy.to(device=self.device, dtype=torch.float32).eval()
        gc.collect()

        embed_key = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        lm_head_key = "paligemma_with_expert.paligemma.lm_head.weight"
        gemma_unused_lm_head = "paligemma_with_expert.gemma_expert.lm_head.weight"

        model_sd = self.policy.model.state_dict()
        model_keys = set(model_sd.keys())
        sf_path = str(self.ckpt_dir / "model.safetensors")

        ignored_heads: List[str] = []
        sf_device = str(self.device) if str(self.device).startswith("cuda") else "cpu"
        with safe_open(sf_path, framework="pt", device=sf_device) as f:
            raw_keys = list(f.keys())
            ckpt_actor_keys = set()
            for k in raw_keys:
                if k.startswith(EXTRA_HEAD_PREFIXES):
                    ignored_heads.append(k)
                else:
                    ckpt_actor_keys.add(k)
            if embed_key not in ckpt_actor_keys and lm_head_key in ckpt_actor_keys:
                ckpt_actor_keys.add(embed_key)
            elif lm_head_key not in ckpt_actor_keys and embed_key in ckpt_actor_keys:
                ckpt_actor_keys.add(lm_head_key)

            missing = sorted(model_keys - ckpt_actor_keys)
            unexpected = sorted(ckpt_actor_keys - model_keys)
            illegal_missing = [k for k in missing if k != gemma_unused_lm_head]
            if illegal_missing or unexpected:
                raise RuntimeError(
                    f"Forensic key mismatch for {ckpt_dir}: "
                    f"illegal_missing={illegal_missing[:10]} (n={len(illegal_missing)}), "
                    f"unexpected={unexpected[:10]} (n={len(unexpected)})"
                )

            # Stream one tensor at a time directly into GPU FP32 storage (zero CPU weight copy!)
            raw_key_set = set(raw_keys)
            with torch.no_grad():
                for idx_k, k in enumerate(raw_keys):
                    if k.startswith(EXTRA_HEAD_PREFIXES):
                        continue
                    t = f.get_tensor(k)
                    dst = model_sd[k]
                    assert tuple(t.shape) == tuple(dst.shape), (
                        f"Shape mismatch on {k}: ckpt={tuple(t.shape)} vs model={tuple(dst.shape)}"
                    )
                    dst.copy_(t)
                    del t
                    if (idx_k + 1) % 64 == 0:
                        gc.collect()
                if embed_key not in raw_key_set and lm_head_key in raw_key_set:
                    model_sd[embed_key].copy_(model_sd[lm_head_key])
                elif lm_head_key not in raw_key_set and embed_key in raw_key_set:
                    model_sd[lm_head_key].copy_(model_sd[embed_key])

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.n_params_checked = 0
        for k, p in self.policy.named_parameters():
            p.requires_grad_(False)
            assert p.dtype == torch.float32, f"Non-FP32 parameter detected: {k} ({p.dtype})"
            self.n_params_checked += 1
        # SAC [P0-2]: Also strictly assert torch.float32 on ALL floating-point buffers
        self.n_float_buffers_checked = 0
        for k, b in self.policy.named_buffers():
            if b.is_floating_point():
                assert b.dtype == torch.float32, f"Non-FP32 float buffer detected: {k} ({b.dtype})"
                self.n_float_buffers_checked += 1

        self.model = self.policy.model
        self.model.config.chunk_size = self.action_horizon
        self.ignored_heads = sorted(ignored_heads)
        self._sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
        self._act_q01 = torch.tensor(act_q01[: self.action_dim], dtype=torch.float32, device=self.device)
        self._act_q99 = torch.tensor(act_q99[: self.action_dim], dtype=torch.float32, device=self.device)
        self._prompt_cache: Dict[str, Tuple[Any, Any]] = {}

    def _tokenize_openpi(self, prompt: str) -> Tuple[Any, Any]:
        if prompt in self._prompt_cache:
            return self._prompt_cache[prompt]
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        toks = list(self._sp.encode(cleaned, add_bos=True)) + list(self._sp.encode("\n"))
        n = len(toks)
        if n < self.max_token_len:
            mask = [True] * n + [False] * (self.max_token_len - n)
            toks = toks + [0] * (self.max_token_len - n)
        else:
            toks = toks[: self.max_token_len]
            mask = [True] * self.max_token_len
        pair = (
            torch.tensor([toks], dtype=torch.long, device=self.device),
            torch.tensor([mask], dtype=torch.bool, device=self.device),
        )
        self._prompt_cache[prompt] = pair
        return pair


def _backbone_checksum(model: Any) -> str:
    h = hashlib.sha256()
    for k, p in sorted(model.named_parameters()):
        assert p.dtype == torch.float32, f"Non-FP32 parameter: {k} ({p.dtype})"
        h.update(f"{k}:{float(p.data.sum().item()):.8e}:{float(p.data.norm().item()):.8e}|".encode("utf-8"))
    return h.hexdigest()


def _is_trainable_expert_param(name: str) -> bool:
    return any(tok in name for tok in ("gemma_expert", "action_in_proj", "action_out_proj", "time_mlp"))


def configure_expert_only_training(model: Any) -> Tuple[List[Any], int, int]:
    """Freezes entire PaliGemma VLM; unfreezes FULL 300M Action Expert in strict FP32."""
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


@_no_grad()
def _prefill_vlm_multi_prompt(
    engine: Pi05BaseMetaWorldFP32Engine,
    imgs_hwc: List[np.ndarray],
    prompts: List[str],
) -> Tuple[Any, Any]:
    """Batched frozen VLM prefill supporting heterogeneous per-sample prompts in strict FP32."""
    import cv2
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, prepare_attention_masks_4d

    rsz = engine.resize_size
    bsz = len(imgs_hwc)
    assert bsz == len(prompts) and bsz >= 1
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
    tok_list = []
    msk_list = []
    for pr in prompts:
        lt, lm = engine._tokenize_openpi(pr)
        tok_list.append(lt)
        msk_list.append(lm)
    lang_tokens = torch.cat(tok_list, dim=0).contiguous()
    lang_masks = torch.cat(msk_list, dim=0).contiguous()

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


def _predict_velocity_diff(
    engine: Pi05BaseMetaWorldFP32Engine,
    prefix_pad_masks: Any,
    pkv: Any,
    x_t: Any,
    t_tensor: Any,
) -> Any:
    """Differentiable Action Expert velocity forward in strict FP32 (frozen VLM KV)."""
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


# =============================================================================
# MetaWorld Few-Shot Demo Collector (Zero-Leakage, Zero-Privilege RGB + 4D Act)
# =============================================================================
def _render_mw_resized(env: Any, rsz: int) -> np.ndarray:
    import cv2

    raw = np.ascontiguousarray(env.render()[::-1, ::-1])
    if raw.shape[0] == rsz and raw.shape[1] == rsz:
        return raw
    return np.ascontiguousarray(cv2.resize(raw, (rsz, rsz), interpolation=cv2.INTER_LINEAR))


def _find_task_wrapper(env: Any) -> Any:
    """SAC [P0-1]: Locate RandomTaskSelectWrapper holding `.tasks` and `.sample_tasks_on_reset`."""
    cur: Any = env
    while cur is not None:
        if hasattr(cur, "tasks") and hasattr(cur, "sample_tasks_on_reset"):
            return cur
        cur = getattr(cur, "env", None)
    return None


def _make_mw_env(env_name: str, make_seed: int) -> Any:
    import gymnasium as gym
    import metaworld

    if not getattr(metaworld, "_has_registered_mw_envs", False):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Overriding environment.*already in registry.*")
            metaworld.register_mw_envs()
        metaworld._has_registered_mw_envs = True

    random.seed(int(make_seed))
    np.random.seed(int(make_seed))
    env = gym.make(
        "Meta-World/MT1",
        env_name=env_name,
        seed=int(make_seed),
        render_mode="rgb_array",
        camera_id=2,
        disable_env_checker=True,
    )
    env.unwrapped.model.cam_pos[2] = MW_CAM2_POS
    assert np.allclose(env.unwrapped.model.cam_pos[2], MW_CAM2_POS, atol=1e-6), (
        f"Failed to set cam_pos[2] for {env_name}: got {env.unwrapped.model.cam_pos[2]}"
    )
    tw = _find_task_wrapper(env)
    assert tw is not None and len(tw.tasks) == 50, (
        f"Expected RandomTaskSelectWrapper with 50 tasks for {env_name}, got tw={tw}"
    )
    tw.sample_tasks_on_reset = False
    return env


def _reset_mw_crn(env: Any, trial_id: int, ep_seed: int) -> np.ndarray:
    """
    SAC [P0-1] Exact port of W2-07 `run_p90_mw_rl_anatomy_pilot.py:652-669`:
      - Locks RandomTaskSelectWrapper.sample_tasks_on_reset = False
      - Deterministically sets tw.tasks[trial_id % 50] on env.unwrapped
      - Runs 15 dummy zero-action physical settle steps and returns the post-settle obs.
    """
    random.seed(int(ep_seed))
    np.random.seed(int(ep_seed))
    tw = _find_task_wrapper(env)
    assert tw is not None and len(tw.tasks) == 50, "RandomTaskSelectWrapper with 50 tasks not found"
    tw.sample_tasks_on_reset = False
    task_obj = tw.tasks[int(trial_id) % len(tw.tasks)]
    env.unwrapped.set_task(task_obj)
    obs, _ = env.reset(seed=int(ep_seed))
    dummy_action = np.zeros(4, dtype=np.float32)
    for _ in range(15):
        obs, _, _, _, _ = env.step(dummy_action)
    return np.asarray(obs, dtype=np.float64)


def preflight_verify_mw_crn_isolation(
    env_name: str,
    eval_tid: int,
    train_tid: int,
    seed: int,
) -> Dict[str, Any]:
    """
    SAC [P0-1] Zero-GPU CPU preflight assertion (~2s):
      1. Verifies identical `(env_name, eval_tid)` reset twice produces `max_abs_diff == 0.0`
         on both `obs` and MuJoCo `qpos`.
      2. Verifies `eval_tid` vs `train_tid` have strictly distinct `_target_pos` (or init obs),
         proving `sample_tasks_on_reset=False` prevents silent cross-split leakage.
    """
    mk_seed = stable_seed(seed, "mw_make", env_name)
    env = _make_mw_env(env_name, make_seed=mk_seed)
    try:
        ep_seed_e = stable_seed(seed, "mw_reset", env_name, eval_tid)
        obs_e1 = _reset_mw_crn(env, trial_id=eval_tid, ep_seed=ep_seed_e)
        qpos_e1 = np.asarray(env.unwrapped.data.qpos, dtype=np.float64).copy()
        tgt_e1 = np.asarray(getattr(env.unwrapped, "_target_pos", obs_e1[-3:]), dtype=np.float64).copy()

        obs_e2 = _reset_mw_crn(env, trial_id=eval_tid, ep_seed=ep_seed_e)
        qpos_e2 = np.asarray(env.unwrapped.data.qpos, dtype=np.float64).copy()
        tgt_e2 = np.asarray(getattr(env.unwrapped, "_target_pos", obs_e2[-3:]), dtype=np.float64).copy()

        obs_repeat_diff = float(np.max(np.abs(obs_e1 - obs_e2)))
        qpos_repeat_diff = float(np.max(np.abs(qpos_e1 - qpos_e2)))
        tgt_repeat_diff = float(np.max(np.abs(tgt_e1 - tgt_e2)))
        assert obs_repeat_diff == 0.0 and qpos_repeat_diff == 0.0 and tgt_repeat_diff == 0.0, (
            f"Non-deterministic CRN reset on {env_name}: obs={obs_repeat_diff}, qpos={qpos_repeat_diff}, tgt={tgt_repeat_diff}"
        )

        ep_seed_t = stable_seed(seed, "mw_reset", env_name, train_tid)
        obs_t = _reset_mw_crn(env, trial_id=train_tid, ep_seed=ep_seed_t)
        tgt_t = np.asarray(getattr(env.unwrapped, "_target_pos", obs_t[-3:]), dtype=np.float64).copy()
        tgt_cross_diff = float(np.max(np.abs(tgt_e1 - tgt_t)))
        obs_cross_diff = float(np.max(np.abs(obs_e1 - obs_t)))
        assert tgt_cross_diff > 1e-6 or obs_cross_diff > 1e-6, (
            f"Eval tid={eval_tid} and Train tid={train_tid} collapsed to identical task on {env_name}!"
        )
        return {
            "env_name": env_name,
            "eval_tid": int(eval_tid),
            "train_tid": int(train_tid),
            "obs_repeat_max_abs_diff": obs_repeat_diff,
            "qpos_repeat_max_abs_diff": qpos_repeat_diff,
            "target_repeat_max_abs_diff": tgt_repeat_diff,
            "eval_vs_train_target_max_abs_diff": round(tgt_cross_diff, 6),
            "eval_vs_train_obs_max_abs_diff": round(obs_cross_diff, 6),
            "passed": True,
        }
    finally:
        env.close()


def collect_fewshot_demos_zero_privilege(
    tasks: List[str],
    task_descs: Dict[str, str],
    task_policy_map: Dict[str, str],
    train_pool: List[int],
    demos_per_task: int,
    max_steps: int,
    action_horizon: int,
    resize_size: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray, str, Dict[str, Any]]:
    """
    Collects strictly `demos_per_task` verified success==True demonstrations per task from
    `train_pool` (disjoint mod 50 from held-out `eval_ids`), storing ONLY:
      - pre-resized 224x224 uint8 RGB frame (zero privileged state!)
      - language prompt
      - raw 4D clipped action chunk of length `action_horizon`
    Computes q01/q99 quantile normalization statistics STRICTLY on these training demos.
    """
    import metaworld.policies as mp

    samples: List[Dict[str, Any]] = []
    all_raw_acts: List[np.ndarray] = []
    demo_meta: Dict[str, Any] = {}

    for env_name in tasks:
        prompt = str(task_descs[env_name])
        pol_cls_name = str(task_policy_map[env_name])
        assert hasattr(mp, pol_cls_name), f"Missing MetaWorld scripted policy: {pol_cls_name}"
        policy = getattr(mp, pol_cls_name)()

        mk_seed = stable_seed(seed, "mw_make", env_name)
        env = _make_mw_env(env_name, make_seed=mk_seed)

        collected_eps: List[Dict[str, Any]] = []
        attempted_tids: List[int] = []
        for tid in train_pool:
            if len(collected_eps) >= demos_per_task:
                break
            attempted_tids.append(int(tid))
            ep_seed = stable_seed(seed, "mw_reset", env_name, tid)
            obs = _reset_mw_crn(env, trial_id=tid, ep_seed=ep_seed)

            ep_imgs: List[np.ndarray] = []
            ep_acts: List[np.ndarray] = []
            success = False
            for _ in range(max_steps):
                img = _render_mw_resized(env, resize_size)
                act = np.clip(np.asarray(policy.get_action(obs), dtype=np.float32), -1.0, 1.0)
                assert act.shape == (4,), f"Expected 4D MetaWorld action, got {act.shape}"
                ep_imgs.append(img)
                ep_acts.append(act)
                obs, _, terminated, truncated, info = env.step(act)
                if bool(info.get("success", 0)):
                    success = True
                    break
                if terminated or truncated:
                    break

            if success and len(ep_acts) >= 1:
                acts_arr = np.stack(ep_acts, axis=0).astype(np.float32)  # (L, 4)
                all_raw_acts.append(acts_arr)
                L = int(acts_arr.shape[0])
                for s in range(L):
                    idxs = [min(s + h, L - 1) for h in range(action_horizon)]
                    chunk_raw = acts_arr[idxs]  # (H, 4)
                    samples.append(
                        {
                            "task": env_name,
                            "prompt": prompt,
                            "img_hwc": ep_imgs[s],
                            "act_chunk_raw": chunk_raw,
                        }
                    )
                collected_eps.append({"trial_id": int(tid), "ep_len": L, "success": True})

        env.close()
        gc.collect()
        assert len(collected_eps) == demos_per_task, (
            f"Only collected {len(collected_eps)}/{demos_per_task} successful demos for {env_name} "
            f"across train_pool={train_pool} (attempted={len(attempted_tids)})"
        )
        demo_meta[env_name] = {
            "n_demos": len(collected_eps),
            "n_attempted_train_ids": len(attempted_tids),
            "train_trial_ids": [e["trial_id"] for e in collected_eps],
            "mean_ep_len": round(float(np.mean([e["ep_len"] for e in collected_eps])), 2),
            "total_frames": int(sum(e["ep_len"] for e in collected_eps)),
        }

    all_acts_concat = np.concatenate(all_raw_acts, axis=0)
    q01, q99, ns_sha = compute_quantile_norm_stats_np(all_acts_concat)
    for smp in samples:
        smp["act_chunk_norm"] = normalize_actions_quantile_np(smp["act_chunk_raw"], q01, q99)

    summary = {
        "n_tasks": len(tasks),
        "demos_per_task": demos_per_task,
        "total_demos": len(tasks) * demos_per_task,
        "total_frames": len(samples),
        "norm_stats_source": "train_demos_only_zero_leakage",
        "norm_stats_sha256": ns_sha,
        "act_q01": [round(float(x), 6) for x in q01],
        "act_q99": [round(float(x), 6) for x in q99],
        "per_task": demo_meta,
    }
    return samples, q01, q99, ns_sha, summary


# =============================================================================
# Step-0 Gradient Variance & Cosine Forensic Audit (Strict FP64 Reduction)
# =============================================================================
def audit_step0_gradient_variance(
    engine: Pi05BaseMetaWorldFP32Engine,
    samples: List[Dict[str, Any]],
    c_ghost_np: np.ndarray,
    seed: int,
    n_probe_frames: int = 8,
    n_mc_draws: int = 8,
) -> Dict[str, Any]:
    """
    Streaming low-RAM unbiased gradient variance & FP64 cosine audit across `n_mc_draws`
    independent ghost-noise draws (holding frames, active-dim noise z_real, and timesteps t fixed).
    Peak CPU RAM <= 2 x 2.4 GB (~4.8 GB) instead of 21+ GB by never caching all draws or all 5 arms.
    """
    assert torch is not None
    device = engine.device
    d_act = engine.action_dim
    D = engine.max_action_dim
    H = engine.action_horizon
    d_pad = D - d_act

    rng = np.random.default_rng(stable_seed(seed, "step0_grad_audit"))
    frame_idxs = rng.choice(len(samples), size=min(n_probe_frames, len(samples)), replace=False).tolist()
    imgs = [samples[i]["img_hwc"] for i in frame_idxs]
    prompts = [samples[i]["prompt"] for i in frame_idxs]
    a_real = np.stack([samples[i]["act_chunk_norm"] for i in frame_idxs], axis=0).astype(np.float32)
    B = len(frame_idxs)

    t_vec = sample_openpi_beta_time_np(B, rng)
    z_real = rng.standard_normal((B, H, d_act)).astype(np.float32)
    z_ghost_draws = [rng.standard_normal((B, H, d_pad)).astype(np.float32) for _ in range(n_mc_draws)]

    prefix_pad_masks, pkv = _prefill_vlm_multi_prompt(engine, imgs, prompts)
    trainable, n_train_params, _ = configure_expert_only_training(engine.model)

    def _compute_flat_grad_into(arm_name: str, z_g: np.ndarray, buf_f32: np.ndarray) -> None:
        for p in trainable:
            p.grad = None
        x_in_np, u_tgt_np = build_arm_flow_inputs_np(arm_name, a_real, z_real, z_g, t_vec, c_ghost_np)
        x_t = torch.from_numpy(x_in_np).to(device=device, dtype=torch.float32)
        u_t = torch.from_numpy(u_tgt_np).to(device=device, dtype=torch.float32)
        t_t = torch.from_numpy(t_vec).to(device=device, dtype=torch.float32)
        v_pred = _predict_velocity_diff(engine, prefix_pad_masks, _clone_pkv(pkv), x_t, t_t)
        if arm_uses_masked_loss(arm_name):
            loss = ((v_pred[:, :, :d_act] - u_t[:, :, :d_act]) ** 2).mean()
        else:
            loss = ((v_pred - u_t) ** 2).mean()
        loss.backward()
        if arm_freezes_ghost_weights(arm_name):
            if engine.model.action_in_proj.weight.grad is not None:
                engine.model.action_in_proj.weight.grad[:, d_act:] = 0.0
            if engine.model.action_out_proj.weight.grad is not None:
                engine.model.action_out_proj.weight.grad[d_act:, :] = 0.0
            if engine.model.action_out_proj.bias is not None and engine.model.action_out_proj.bias.grad is not None:
                engine.model.action_out_proj.bias.grad[d_act:] = 0.0
        off = 0
        for p in trainable:
            sz = int(p.numel())
            if p.grad is not None:
                buf_f32[off : off + sz] = p.grad.detach().cpu().numpy().reshape(-1)
            else:
                buf_f32[off : off + sz] = 0.0
            p.grad = None
            off += sz

    # Evaluate arm1_veto1a_masked_loss FIRST so we only keep ONE reference vector `ref_g` in RAM
    audit_order = (
        "arm1_veto1a_masked_loss",
        "arm0_vanilla_32d",
        "arm2a_veto1b_zeropad_masked",
        "arm2b_veto1c_rescaled_zeropad",
        "arm3_ours_isoshell_masked",
    )
    buf_f32 = np.empty((n_train_params,), dtype=np.float32)
    sum_g = np.zeros((n_train_params,), dtype=np.float64)
    ref_g: Optional[np.ndarray] = None

    out: Dict[str, Any] = {}
    cross_cos: Dict[str, float] = {}

    for arm_name in audit_order:
        draws = z_ghost_draws if arm_name in ("arm0_vanilla_32d", "arm1_veto1a_masked_loss") else z_ghost_draws[:2]
        K = len(draws)
        sum_g.fill(0.0)
        sum_sq_norm = 0.0

        # Pass 1: exact streaming mean & sum of squared norms in FP64
        for zg in draws:
            _compute_flat_grad_into(arm_name, zg, buf_f32)
            sum_g += buf_f32
            sum_sq_norm += float(np.dot(buf_f32.astype(np.float64), buf_f32.astype(np.float64)))

        mean_g = sum_g / float(K)
        signal_sq = float(np.dot(mean_g, mean_g))
        if K > 2:
            # Exact algebraic identity: sum ||g_k - mean||^2 = sum ||g_k||^2 - K ||mean||^2
            noise_var = max(0.0, (sum_sq_norm - float(K) * signal_sq) / float(K - 1))
        else:
            # K == 2 deterministic check: 2 * (0.5*(||g0||^2+||g1||^2) - ||mean||^2) = 0.5*||g1-g0||^2
            noise_var = max(0.0, 2.0 * (sum_sq_norm - 2.0 * signal_sq))
        total_sq = signal_sq + noise_var

        # Pass 2: exact FP64 cosine of each draw against `mean_g` (zero extra array storage!)
        cos_list: List[float] = []
        for zg in draws:
            _compute_flat_grad_into(arm_name, zg, buf_f32)
            cos_list.append(fp64_cosine_similarity(buf_f32, mean_g))

        out[arm_name] = {
            "n_draws": K,
            "grad_signal_l2": round(math.sqrt(max(0.0, signal_sq)), 6),
            "ghost_noise_var_l2": round(math.sqrt(max(0.0, noise_var)), 6),
            "ghost_noise_var_frac_pct": round(100.0 * noise_var / max(1e-18, total_sq), 3),
            "mean_cos_to_expected_grad": round(float(np.mean(cos_list)), 6),
            "min_cos_to_expected_grad": round(float(np.min(cos_list)), 6),
        }

        if arm_name == "arm1_veto1a_masked_loss":
            ref_g = mean_g.copy()
            cross_cos[arm_name] = 1.0
        else:
            assert ref_g is not None
            cross_cos[arm_name] = round(fp64_cosine_similarity(mean_g, ref_g), 6)

        del mean_g
        gc.collect()

    del buf_f32, sum_g, ref_g, prefix_pad_masks, pkv
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "per_arm": {a: out[a] for a in ALL_ARMS},
        "cos_vs_unbiased_masked_grad": {a: cross_cos[a] for a in ALL_ARMS},
    }


# =============================================================================
# Strict 1.00x Single-Stream ODE Evaluation (Train-Matched Ghost Policy)
# =============================================================================
@_no_grad()
def infer_chunk_eval_1x(
    engine: Pi05BaseMetaWorldFP32Engine,
    arm_name: str,
    c_ghost_t: Any,
    img_hwc: np.ndarray,
    prompt: str,
    step_seed: int,
    num_steps: int,
    zero_real_noise: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Strict 1.00x single-stream deterministic Euler ODE (t: 1.0 -> 0.0, dt = -1/num_steps).
    Matches each arm's exact training distribution:
      - arm0 / arm1 : 32D z ~ N(0,I) (or z_real=0 when zero_real_noise=True), standard ODE
      - arm2a       : ghost clamped to 0 at every t
      - arm2b       : active state x_real integrated normally, fed into network scaled by sqrt(D/d)
                      with ghost=0 (100% consistent with Inverted-Dropout training input!)
      - arm3        : ghost clamped to t * C_g at every t (exact algebraic shell-buffer equivalence)
    """
    assert torch is not None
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
    scale = float(arm_active_input_scale(arm_name, d_act, D))

    prefix_pad_masks, pkv = _prefill_vlm_multi_prompt(engine, [img_hwc], [prompt])
    g = torch.Generator(device=device).manual_seed(int(step_seed))
    x_raw = torch.randn((1, H, D), generator=g, device=device, dtype=torch.float32)
    if zero_real_noise:
        x_raw[:, :, :d_act] = 0.0

    dt = -1.0 / float(num_steps)
    if arm_name in ("arm0_vanilla_32d", "arm1_veto1a_masked_loss"):
        x = x_raw
        for step in range(num_steps):
            t_val = 1.0 + step * dt
            t_tensor = torch.full((1,), t_val, device=device, dtype=torch.float32)
            v = _predict_velocity_diff(engine, prefix_pad_masks, _clone_pkv(pkv), x, t_tensor)
            x = x + dt * v
        x_real_final = x[:, :, :d_act]
    else:
        x_real = x_raw[:, :, :d_act].clone()
        zeros_ghost = torch.zeros((1, H, D - d_act), device=device, dtype=torch.float32)
        for step in range(num_steps):
            t_val = 1.0 + step * dt
            t_tensor = torch.full((1,), t_val, device=device, dtype=torch.float32)
            if arm_name == "arm3_ours_isoshell_masked":
                x_ghost = float(t_val) * c_ghost_t
                x_in = torch.cat([x_real, x_ghost], dim=-1)
            elif arm_name == "arm2b_veto1c_rescaled_zeropad":
                x_in = torch.cat([scale * x_real, zeros_ghost], dim=-1)
            else:  # arm2a_veto1b_zeropad_masked
                x_in = torch.cat([x_real, zeros_ghost], dim=-1)
            v = _predict_velocity_diff(engine, prefix_pad_masks, _clone_pkv(pkv), x_in, t_tensor)
            x_real = x_real + dt * v[:, :, :d_act]
        x_real_final = x_real

    unnorm = (x_real_final + 1.0) / 2.0 * (engine._act_q99 - engine._act_q01 + 1e-6) + engine._act_q01
    chunk = np.clip(unnorm[0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)

    if use_cuda_timing:
        ev_e.record()
        torch.cuda.synchronize(device)
        ms = float(ev_s.elapsed_time(ev_e))
    else:
        ms = (time.perf_counter() - t0) * 1000.0
    return chunk, ms


def eval_all_tasks_crn(
    engine: Pi05BaseMetaWorldFP32Engine,
    arm_name: str,
    c_ghost_t: Any,
    tasks: List[str],
    task_descs: Dict[str, str],
    eval_ids: List[int],
    max_steps: int,
    replan_steps: int,
    num_steps: int,
    seed: int,
    zero_real_noise: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    all_episodes: List[Dict[str, Any]] = []
    per_task_sr: Dict[str, float] = {}
    ms_list: List[float] = []

    for env_name in tasks:
        prompt = str(task_descs[env_name])
        mk_seed = stable_seed(seed, "mw_make", env_name)
        env = _make_mw_env(env_name, make_seed=mk_seed)
        t_succ = 0
        for tid in eval_ids:
            ep_seed = stable_seed(seed, "mw_reset", env_name, tid)
            _ = _reset_mw_crn(env, trial_id=tid, ep_seed=ep_seed)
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
                        c_ghost_t=c_ghost_t,
                        img_hwc=img,
                        prompt=prompt,
                        step_seed=step_seed,
                        num_steps=num_steps,
                        zero_real_noise=zero_real_noise,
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
            t_succ += int(success)
            all_episodes.append(
                {
                    "ep_key": f"{env_name}::tid{tid}",
                    "task": env_name,
                    "trial_id": int(tid),
                    "success": bool(success),
                    "steps": int(steps),
                }
            )
        env.close()
        per_task_sr[env_name] = round(100.0 * t_succ / max(1, len(eval_ids)), 2)

    n_ok = sum(1 for e in all_episodes if e["success"])
    return {
        "n_episodes": len(all_episodes),
        "n_success": n_ok,
        "pooled_sr_pct": round(100.0 * n_ok / max(1, len(all_episodes)), 2),
        "per_task_sr_pct": per_task_sr,
        "mean_chunk_ms": round(float(np.mean(ms_list)), 3) if ms_list else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "zero_real_noise": bool(zero_real_noise),
        "episodes": all_episodes,
    }


# =============================================================================
# Large-Batch Few-Shot Flow-Matching SFT Trainer (16 Frames x 4 Timesteps = B64)
# =============================================================================
def train_and_eval_one_arm(
    engine: Pi05BaseMetaWorldFP32Engine,
    arm_name: str,
    base_snap_cpu: Dict[str, Any],
    base_checksum: str,
    samples: List[Dict[str, Any]],
    c_ghost_np: np.ndarray,
    tasks: List[str],
    task_descs: Dict[str, str],
    eval_ids: List[int],
    *,
    total_steps: int,
    eval_steps: List[int],
    frames_per_step: int,
    timesteps_per_frame: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    warmup_steps: int,
    max_steps: int,
    replan_steps: int,
    num_steps: int,
    seed: int,
) -> Dict[str, Any]:
    """
    Trains ONE arm from identical Pi0.5-Base FP32 snapshot with identical CRN training stream:
      - Effective batch size = frames_per_step * timesteps_per_frame (default 16 * 4 = 64).
      - Frozen VLM prefill computed ONCE per step on `frames_per_step` images, then expanded
        across `timesteps_per_frame` independent (t, z) draws (exact unbiased CFM gradient,
        4x VLM speedup with zero approximation and <24 GB VRAM!).
      - Enforces exact zero drift (`max_abs_drift == 0.0`) on frozen ghost slices for
        arm2a / arm2b / arm3 (even under AdamW decoupled weight decay).
    """
    assert torch is not None
    t_arm_start = time.perf_counter()
    device = engine.device
    d_act = engine.action_dim
    D = engine.max_action_dim
    H = engine.action_horizon
    d_pad = D - d_act

    restore_expert_weights(engine.model, base_snap_cpu)
    chk = _backbone_checksum(engine.model)
    assert chk == base_checksum, f"[{arm_name}] Base snapshot checksum mismatch!"

    trainable, n_train, n_frozen = configure_expert_only_training(engine.model)
    c_ghost_t = torch.from_numpy(c_ghost_np).to(device=device, dtype=torch.float32)

    # Save exact initial frozen ghost slices for zero-drift restoration & audit
    w_in_ghost_init = engine.model.action_in_proj.weight.data[:, d_act:].detach().clone()
    w_out_ghost_init = engine.model.action_out_proj.weight.data[d_act:, :].detach().clone()
    b_out_ghost_init = (
        engine.model.action_out_proj.bias.data[d_act:].detach().clone()
        if engine.model.action_out_proj.bias is not None
        else None
    )

    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(lr),
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=float(weight_decay),
    )

    # Stratified task index lists so every step draws balanced frames across all 4 tasks
    by_task_idxs: Dict[str, List[int]] = {t: [] for t in tasks}
    for idx, smp in enumerate(samples):
        by_task_idxs[smp["task"]].append(idx)
    per_task_k = max(1, frames_per_step // len(tasks))

    # CRN stream identical across ALL 5 arms for frames, t, z_real (and separate RNG for z_ghost)
    rng_shared = np.random.default_rng(stable_seed(seed, "sft_shared_crn_stream"))
    rng_ghost = np.random.default_rng(stable_seed(seed, "sft_ghost_crn_stream"))

    loss_history: List[Dict[str, float]] = []
    ckpt_evals: Dict[str, Dict[str, Any]] = {}
    eval_step_set = set(int(s) for s in eval_steps)

    eff_bsz = frames_per_step * timesteps_per_frame
    print(
        f"[{arm_name}] START SFT: total_steps={total_steps}, eff_B={eff_bsz} "
        f"({frames_per_step} frames x {timesteps_per_frame} t), lr={lr}, "
        f"trainable={n_train/1e6:.2f}M, frozen={n_frozen/1e6:.2f}M",
        flush=True,
    )

    for step in range(1, total_steps + 1):
        # Cosine schedule with linear warmup (aligned with pi05_base config)
        if step <= warmup_steps:
            cur_lr = float(lr) * (float(step) / float(max(1, warmup_steps)))
        else:
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cur_lr = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        chosen: List[int] = []
        for t_name in tasks:
            pool = by_task_idxs[t_name]
            picks = rng_shared.integers(0, len(pool), size=(per_task_k,)).tolist()
            chosen.extend(pool[p] for p in picks)
        while len(chosen) < frames_per_step:
            chosen.append(int(rng_shared.integers(0, len(samples))))
        chosen = chosen[:frames_per_step]

        imgs = [samples[i]["img_hwc"] for i in chosen]
        prompts = [samples[i]["prompt"] for i in chosen]
        a_real_base = np.stack([samples[i]["act_chunk_norm"] for i in chosen], axis=0).astype(np.float32)  # (F, H, 4)

        # Shared CRN draws across ALL 5 arms: (K_t * F)
        a_real_rep = np.tile(a_real_base, (timesteps_per_frame, 1, 1))  # (B, H, 4)
        t_vec = sample_openpi_beta_time_np(eff_bsz, rng_shared)
        z_real = rng_shared.standard_normal((eff_bsz, H, d_act)).astype(np.float32)
        z_ghost = rng_ghost.standard_normal((eff_bsz, H, d_pad)).astype(np.float32)

        x_in_np, u_tgt_np = build_arm_flow_inputs_np(arm_name, a_real_rep, z_real, z_ghost, t_vec, c_ghost_np)

        # Single frozen VLM prefill on `frames_per_step` images; accumulate over `timesteps_per_frame` chunks
        prefix_pad_masks, pkv = _prefill_vlm_multi_prompt(engine, imgs, prompts)
        optimizer.zero_grad(set_to_none=True)
        step_loss_active = 0.0
        step_loss_total = 0.0

        for k_idx in range(timesteps_per_frame):
            s0 = k_idx * frames_per_step
            s1 = s0 + frames_per_step
            x_t = torch.from_numpy(x_in_np[s0:s1]).to(device=device, dtype=torch.float32)
            u_t = torch.from_numpy(u_tgt_np[s0:s1]).to(device=device, dtype=torch.float32)
            t_t = torch.from_numpy(t_vec[s0:s1]).to(device=device, dtype=torch.float32)

            v_pred = _predict_velocity_diff(engine, prefix_pad_masks, _clone_pkv(pkv), x_t, t_t)
            mse_active = ((v_pred[:, :, :d_act] - u_t[:, :, :d_act]) ** 2).mean()
            if arm_uses_masked_loss(arm_name):
                loss_k = mse_active
            else:
                loss_k = ((v_pred - u_t) ** 2).mean()
            (loss_k / float(timesteps_per_frame)).backward()
            step_loss_active += float(mse_active.detach().item()) / float(timesteps_per_frame)
            step_loss_total += float(loss_k.detach().item()) / float(timesteps_per_frame)

        del prefix_pad_masks, pkv

        if arm_freezes_ghost_weights(arm_name):
            if engine.model.action_in_proj.weight.grad is not None:
                engine.model.action_in_proj.weight.grad[:, d_act:] = 0.0
            if engine.model.action_out_proj.weight.grad is not None:
                engine.model.action_out_proj.weight.grad[d_act:, :] = 0.0
            if engine.model.action_out_proj.bias is not None and engine.model.action_out_proj.bias.grad is not None:
                engine.model.action_out_proj.bias.grad[d_act:] = 0.0

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, float(grad_clip)).item())
        optimizer.step()

        # Restore exact initial frozen ghost slices to eliminate AdamW decoupled weight decay drift
        if arm_freezes_ghost_weights(arm_name):
            with torch.no_grad():
                engine.model.action_in_proj.weight.data[:, d_act:].copy_(w_in_ghost_init)
                engine.model.action_out_proj.weight.data[d_act:, :].copy_(w_out_ghost_init)
                if b_out_ghost_init is not None:
                    engine.model.action_out_proj.bias.data[d_act:].copy_(b_out_ghost_init)

        if step == 1 or step % 50 == 0 or step in eval_step_set:
            loss_history.append(
                {
                    "step": int(step),
                    "lr": round(cur_lr, 8),
                    "loss_total": round(step_loss_total, 6),
                    "loss_active_4d": round(step_loss_active, 6),
                    "grad_norm": round(grad_norm, 5),
                }
            )
            if step % 100 == 0 or step == 1:
                print(
                    f"  [{arm_name}] step={step:4d}/{total_steps} lr={cur_lr:.2e} "
                    f"loss_tot={step_loss_total:.4f} loss_4d={step_loss_active:.4f} gnorm={grad_norm:.3f}",
                    flush=True,
                )

        if step in eval_step_set:
            ev = eval_all_tasks_crn(
                engine=engine,
                arm_name=arm_name,
                c_ghost_t=c_ghost_t,
                tasks=tasks,
                task_descs=task_descs,
                eval_ids=eval_ids,
                max_steps=max_steps,
                replan_steps=replan_steps,
                num_steps=num_steps,
                seed=seed,
                zero_real_noise=False,
            )
            ckpt_evals[str(step)] = ev
            print(
                f"  [{arm_name}] EVAL step={step:4d} -> pooled_sr={ev['pooled_sr_pct']:5.2f}% "
                f"({ev['n_success']}/{ev['n_episodes']}) per_task={ev['per_task_sr_pct']} ({ev['elapsed_s']}s)",
                flush=True,
            )

    # Diagnostic orthogonal compatibility check with VLA-06 (z_real=0) at final step
    final_z0_eval = eval_all_tasks_crn(
        engine=engine,
        arm_name=arm_name,
        c_ghost_t=c_ghost_t,
        tasks=tasks,
        task_descs=task_descs,
        eval_ids=eval_ids,
        max_steps=max_steps,
        replan_steps=replan_steps,
        num_steps=num_steps,
        seed=seed,
        zero_real_noise=True,
    )
    print(
        f"  [{arm_name}] DIAG_VLA06_Z0 step={total_steps} -> pooled_sr={final_z0_eval['pooled_sr_pct']:5.2f}% "
        f"per_task={final_z0_eval['per_task_sr_pct']}",
        flush=True,
    )

    # Forensic post-training weight-drift audit (ghost vs active energy share!)
    with torch.no_grad():
        dw_in = engine.model.action_in_proj.weight.data.detach().cpu() - base_snap_cpu["action_in_proj.weight"]
        dw_out = engine.model.action_out_proj.weight.data.detach().cpu() - base_snap_cpu["action_out_proj.weight"]
        in_act_e = float((dw_in[:, :d_act].double() ** 2).sum().item())
        in_gh_e = float((dw_in[:, d_act:].double() ** 2).sum().item())
        out_act_e = float((dw_out[:d_act, :].double() ** 2).sum().item())
        out_gh_e = float((dw_out[d_act:, :].double() ** 2).sum().item())
        ghost_win_max_drift = float(
            (engine.model.action_in_proj.weight.data[:, d_act:] - w_in_ghost_init).abs().max().item()
        )
        ghost_wout_max_drift = float(
            (engine.model.action_out_proj.weight.data[d_act:, :] - w_out_ghost_init).abs().max().item()
        )
        if arm_freezes_ghost_weights(arm_name):
            assert ghost_win_max_drift == 0.0 and ghost_wout_max_drift == 0.0, (
                f"[{arm_name}] Frozen ghost drift violated: in={ghost_win_max_drift}, out={ghost_wout_max_drift}"
            )

    weight_audit = {
        "action_in_proj_ghost_energy_share_pct": round(100.0 * in_gh_e / max(1e-18, in_act_e + in_gh_e), 3),
        "action_out_proj_ghost_energy_share_pct": round(100.0 * out_gh_e / max(1e-18, out_act_e + out_gh_e), 3),
        "action_in_proj_active_l2": round(math.sqrt(max(0.0, in_act_e)), 6),
        "action_out_proj_active_l2": round(math.sqrt(max(0.0, out_act_e)), 6),
        "ghost_win_max_abs_drift": ghost_win_max_drift,
        "ghost_wout_max_abs_drift": ghost_wout_max_drift,
    }

    del optimizer, w_in_ghost_init, w_out_ghost_init, b_out_ghost_init
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "arm_name": arm_name,
        "elapsed_s": round(time.perf_counter() - t_arm_start, 2),
        "loss_history": loss_history,
        "weight_audit": weight_audit,
        "ckpt_evals": ckpt_evals,
        "final_z0_diag_eval": final_z0_eval,
    }


# =============================================================================
# Comprehensive Zero-GPU Offline Unit Test Suite (`--unit_test`)
# =============================================================================
def run_unit_tests() -> None:
    print("[UNIT_TEST] Running W2-13 (ISO-SHELL SFT) offline verification suite...", flush=True)

    # 1. Disjoint mod-50 split verification
    s_ids, e_ids, t_ids = build_disjoint_mw_splits(8, 16, 50)
    assert len(s_ids) == 8 and len(e_ids) == 16 and len(t_ids) == 26
    assert set(e_ids).isdisjoint(set(t_ids))

    # 2. Stiefel shell geometry & exact FP32 algebraic equivalence
    C_g = build_ortho_shell_np(horizon=5, d_pad=28, seed=777)
    assert C_g.shape == (1, 5, 28) and C_g.dtype == np.float32
    norms = np.linalg.norm(C_g[0], axis=-1)
    assert np.allclose(norms, math.sqrt(28.0), atol=1e-5), f"Bad shell norms: {norms}"
    assert np.allclose(C_g[0].mean(axis=-1), 0.0, atol=1e-5)
    gram = (C_g[0].astype(np.float64) @ C_g[0].astype(np.float64).T) / 28.0
    assert np.allclose(gram, np.eye(5), atol=1e-5), f"Non-orthogonal shell: {gram}"

    rng = np.random.default_rng(123)
    w_in = rng.standard_normal((1024, 32)).astype(np.float32) * 0.02
    b_in = rng.standard_normal((1024,)).astype(np.float32) * 0.01
    x_act = rng.standard_normal((5, 4)).astype(np.float32)
    for t_val in (0.001, 0.2, 0.6, 1.0):
        err = verify_shell_buffer_algebraic_equivalence_np(w_in, b_in, x_act, C_g[0], t_val)
        assert err < 1e-5, f"Algebraic equivalence error too large at t={t_val}: {err}"

    # 3. Time-Consistent Conditional Second Moment Theorem (empirical MC check vs theory)
    #    Verifies: at t=1, Vanilla==Rescaled==IsoShell==32 (ZeroPad==4);
    #              at t=0, Vanilla==ZeroPad==IsoShell==||a||^2 (Rescaled==8*||a||^2 distortion!)
    B_mc = 4096
    a_unit = np.zeros((B_mc, 5, 4), dtype=np.float32)
    a_unit[:, :, 0] = 1.0  # ||a_1||^2 == 1.0
    z_r = rng.standard_normal((B_mc, 5, 4)).astype(np.float32)
    z_g = rng.standard_normal((B_mc, 5, 28)).astype(np.float32)
    theo = theoretical_second_moment_profiles(4, 32, 1.0)
    assert abs(theo["isoshell"]["t=1.00"] - 32.0) < 1e-6 and abs(theo["isoshell"]["t=0.00"] - 1.0) < 1e-6
    assert abs(theo["rescaled_zeropad"]["t=1.00"] - 32.0) < 1e-6 and abs(theo["rescaled_zeropad"]["t=0.00"] - 8.0) < 1e-6
    assert abs(theo["zeropad"]["t=1.00"] - 4.0) < 1e-6 and abs(theo["zeropad"]["t=0.00"] - 1.0) < 1e-6

    for t_chk, key in ((1.0, "t=1.00"), (0.5, "t=0.50"), (0.0, "t=0.00")):
        tv = np.full((B_mc,), t_chk, dtype=np.float32)
        for arm_name, t_key in (
            ("arm0_vanilla_32d", "pretrained_target"),
            ("arm2a_veto1b_zeropad_masked", "zeropad"),
            ("arm2b_veto1c_rescaled_zeropad", "rescaled_zeropad"),
            ("arm3_ours_isoshell_masked", "isoshell"),
        ):
            xin, _ = build_arm_flow_inputs_np(arm_name, a_unit, z_r, z_g, tv, C_g)
            emp_m2 = float(np.mean(np.sum(xin.astype(np.float64) ** 2, axis=-1)))
            exp_m2 = theo[t_key][key]
            assert abs(emp_m2 - exp_m2) < 0.35, f"M2 mismatch {arm_name} {key}: emp={emp_m2:.3f} vs exp={exp_m2:.3f}"

    # 4. Quantile normalization round-trip (zero leakage)
    raw_a = rng.uniform(-1.0, 1.0, size=(500, 4)).astype(np.float32)
    q01, q99, sha = compute_quantile_norm_stats_np(raw_a)
    assert len(sha) == 64
    rec = unnormalize_actions_quantile_np(normalize_actions_quantile_np(raw_a, q01, q99), q01, q99)
    assert float(np.max(np.abs(rec - raw_a))) < 1e-5

    # 5. OpenPI Beta(1.5, 1.0) time sampling range & skew check
    ts = sample_openpi_beta_time_np(20000, rng)
    assert float(ts.min()) >= 0.001 - 1e-6 and float(ts.max()) <= 1.0 + 1e-6
    assert abs(float(ts.mean()) - 0.6) < 0.02, f"Expected Beta(1.5,1) mean ~0.6, got {ts.mean()}"

    # 6. FP64 cosine bound check
    c_self = fp64_cosine_similarity(np.ones(100000, dtype=np.float32), np.ones(100000, dtype=np.float32))
    assert abs(c_self - 1.0) < 1e-12

    # 7. SAC [P1-1] Strict Fuse 1 & Fuse 2 decision logic tests
    f1_no = evaluate_fuse1_vanilla_vs_ours({200: 5.0, 400: 10.0, 600: 10.0}, {200: 5.0, 400: 12.0, 600: 12.0}, 600)
    assert not f1_no["passed"] and f1_no["decision"] == "EARLY_STOP_FUSE1_NO_LEARNING"
    f1_weak = evaluate_fuse1_vanilla_vs_ours({200: 30.0, 400: 35.0, 600: 40.0}, {200: 45.0, 400: 50.0, 600: 49.9}, 600)
    assert not f1_weak["passed"] and f1_weak["decision"] == "EARLY_STOP_FUSE1_GAIN_LT_10PP"
    f1_ok = evaluate_fuse1_vanilla_vs_ours({200: 20.0, 400: 30.0, 600: 35.0}, {200: 30.0, 400: 45.0, 600: 45.0}, 600)
    assert f1_ok["passed"] and f1_ok["decision"] == "PASS_FUSE1_CONTINUE_TO_VETO1_ARMS"

    def _mk_res(sr_n: int, n: int = 64) -> Dict[str, Any]:
        eps = [{"ep_key": f"t::tid{i}", "success": (i < sr_n)} for i in range(n)]
        return {"pooled_sr_pct": round(100.0 * sr_n / n, 2), "episodes": eps}

    f2_pass = evaluate_fuse2_verdict(
        {
            "arm0_vanilla_32d": _mk_res(24),
            "arm1_veto1a_masked_loss": _mk_res(28),
            "arm2a_veto1b_zeropad_masked": _mk_res(28),
            "arm2b_veto1c_rescaled_zeropad": _mk_res(30),
            "arm3_ours_isoshell_masked": _mk_res(36),
        }
    )
    assert f2_pass["overall_pass"] and f2_pass["decision"] == "PASS_TIER1_APPROVE_TIER2"

    f2_zp_tie = evaluate_fuse2_verdict(
        {
            "arm0_vanilla_32d": _mk_res(24),
            "arm1_veto1a_masked_loss": _mk_res(28),
            "arm2a_veto1b_zeropad_masked": _mk_res(34),
            "arm2b_veto1c_rescaled_zeropad": _mk_res(30),
            "arm3_ours_isoshell_masked": _mk_res(36),
        }
    )
    assert not f2_zp_tie["overall_pass"] and f2_zp_tie["decision"] == "EARLY_STOP_VETO1_ZEROPAD_MATCHES"

    f2_rs_tie = evaluate_fuse2_verdict(
        {
            "arm0_vanilla_32d": _mk_res(24),
            "arm1_veto1a_masked_loss": _mk_res(28),
            "arm2a_veto1b_zeropad_masked": _mk_res(28),
            "arm2b_veto1c_rescaled_zeropad": _mk_res(36),
            "arm3_ours_isoshell_masked": _mk_res(36),
        }
    )
    assert not f2_rs_tie["overall_pass"] and f2_rs_tie["decision"] == "EARLY_STOP_VETO1_RESCALED_MATCHES"

    # 8. Check W207_DIR metaworld_config.json dependency
    mw_cfg = W207_DIR / "metaworld_config.json"
    assert mw_cfg.exists(), f"Missing metaworld_config.json at {mw_cfg}"
    cfg_data = json.loads(mw_cfg.read_text(encoding="utf-8"))
    for t_name in PRE_REGISTERED_TASKS:
        assert t_name in cfg_data["TASK_DESCRIPTIONS"], f"Missing desc: {t_name}"
        assert t_name in cfg_data["TASK_POLICY_MAPPING"], f"Missing policy map: {t_name}"

    print("[UNIT_TEST] ALL 8/8 CHECKS PASSED!", flush=True)


# =============================================================================
# Main Entrypoint
# =============================================================================
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="W2-13 (P108) ISO-SHELL SFT Tier-1 Pilot (Strict FP32)")
    ap.add_argument("--unit_test", action="store_true", help="Run zero-GPU offline unit tests and exit")
    ap.add_argument(
        "--mw_preflight_only",
        action="store_true",
        help="Run zero-GPU CPU MetaWorld CRN reset & cross-split isolation preflight and exit",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from existing out_json and skip finished arms")
    ap.add_argument("--ckpt_dir", type=str, default=PI05_BASE_DEFAULT)
    ap.add_argument("--tokenizer_path", type=str, default=TOKENIZER_DEFAULT)
    ap.add_argument("--out_json", type=str, default=OUT_JSON_DEFAULT)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--demos_per_task", type=int, default=8)
    ap.add_argument("--eval_trials", type=int, default=16)
    ap.add_argument("--max_steps", type=int, default=150)
    ap.add_argument("--action_horizon", type=int, default=5)
    ap.add_argument("--replan_steps", type=int, default=5)
    ap.add_argument("--num_steps", type=int, default=5)
    ap.add_argument("--total_steps", type=int, default=600)
    ap.add_argument("--eval_steps", type=str, default="200,400,600")
    ap.add_argument("--frames_per_step", type=int, default=16)
    ap.add_argument("--timesteps_per_frame", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--warmup_steps", type=int, default=50)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.unit_test:
        run_unit_tests()
        return

    _, eval_ids, train_pool = build_disjoint_mw_splits(screen_trials=8, eval_trials=args.eval_trials, pool_size=50)
    tasks = list(PRE_REGISTERED_TASKS)

    if args.mw_preflight_only:
        pf = preflight_verify_mw_crn_isolation(tasks[0], eval_ids[0], train_pool[0], args.seed)
        print(f"[MW_PREFLIGHT_ONLY] PASS: {json.dumps(pf)}", flush=True)
        return

    assert torch is not None, "PyTorch is required to run GPU Tier-1 pilot."
    t_all = time.perf_counter()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    eval_steps = sorted({int(x.strip()) for x in args.eval_steps.split(",") if x.strip()})
    assert args.total_steps in eval_steps, f"total_steps={args.total_steps} must be in eval_steps={eval_steps}"

    mw_cfg = json.loads((W207_DIR / "metaworld_config.json").read_text(encoding="utf-8"))
    task_descs = mw_cfg["TASK_DESCRIPTIONS"]
    task_pol_map = mw_cfg["TASK_POLICY_MAPPING"]
    out_path = pathlib.Path(args.out_json)

    # SAC [P0-1]: Run CRN determinism & cross-split isolation preflight on task 0 before demo collection
    mw_crn_preflight = preflight_verify_mw_crn_isolation(tasks[0], eval_ids[0], train_pool[0], args.seed)
    print(f"[W2-13 P108] MW CRN Preflight PASS: {json.dumps(mw_crn_preflight)}", flush=True)

    print(
        f"[W2-13 P108] Collecting {args.demos_per_task} demos/task across {tasks} "
        f"(train_pool={train_pool[0]}..{train_pool[-1]}, blind eval_ids={eval_ids[0]}..{eval_ids[-1]})...",
        flush=True,
    )
    samples, q01, q99, ns_sha, demo_summary = collect_fewshot_demos_zero_privilege(
        tasks=tasks,
        task_descs=task_descs,
        task_policy_map=task_pol_map,
        train_pool=train_pool,
        demos_per_task=args.demos_per_task,
        max_steps=args.max_steps,
        action_horizon=args.action_horizon,
        resize_size=224,
        seed=args.seed,
    )
    print(
        f"[W2-13 P108] Collected {demo_summary['total_demos']} demos ({demo_summary['total_frames']} frames), "
        f"norm_stats_sha256={ns_sha[:12]}..., rss_mb={_current_rss_mb()}",
        flush=True,
    )
    gc.collect()

    engine = Pi05BaseMetaWorldFP32Engine(
        ckpt_dir=args.ckpt_dir,
        tokenizer_path=args.tokenizer_path,
        act_q01=q01,
        act_q99=q99,
        resize_size=224,
        action_horizon=args.action_horizon,
        num_steps=args.num_steps,
        device=args.device,
    )
    base_snap_cpu = snapshot_expert_weights_cpu(engine.model)
    base_checksum = _backbone_checksum(engine.model)
    rss_after_load_mb = _current_rss_mb()
    vram_after_load_mb = (
        round(float(torch.cuda.memory_allocated(engine.device)) / (1024.0**2), 1)
        if torch.cuda.is_available() and engine.device.type == "cuda"
        else 0.0
    )
    print(
        f"[W2-13 P108] Pi0.5-Base streaming FP32 loaded: rss_mb={rss_after_load_mb}, vram_mb={vram_after_load_mb}",
        flush=True,
    )

    c_ghost_np = build_ortho_shell_np(horizon=args.action_horizon, d_pad=engine.max_action_dim - engine.action_dim, seed=777)

    # Exact FP32 algebraic equivalence runtime assertion on real Pi0.5-Base action_in_proj
    w_in_np = engine.model.action_in_proj.weight.detach().cpu().numpy()
    b_in_np = engine.model.action_in_proj.bias.detach().cpu().numpy()
    rng_eq = np.random.default_rng(stable_seed(args.seed, "alg_eq"))
    x_probe = rng_eq.standard_normal((args.action_horizon, engine.action_dim)).astype(np.float32)
    alg_eq_max_err = max(
        verify_shell_buffer_algebraic_equivalence_np(w_in_np, b_in_np, x_probe, c_ghost_np[0], tv)
        for tv in (0.001, 0.25, 0.5, 0.75, 1.0)
    )
    assert alg_eq_max_err < 1e-5, f"Real Pi0.5-Base algebraic equivalence failed: {alg_eq_max_err}"

    # SAC [P1-2]: Resume support with strict cryptographic lineage & config match
    resumed_payload: Optional[Dict[str, Any]] = None
    if args.resume and out_path.exists():
        cand = json.loads(out_path.read_text(encoding="utf-8"))
        if (
            cand.get("base_checksum_sha256") == base_checksum
            and cand.get("demo_summary", {}).get("norm_stats_sha256") == ns_sha
            and cand.get("config", {}).get("total_steps") == args.total_steps
            and cand.get("config", {}).get("seed") == args.seed
        ):
            resumed_payload = cand
            print(
                f"[W2-13 P108] RESUME verified! Existing arms={sorted(resumed_payload.get('arm_results', {}).keys())}",
                flush=True,
            )
        else:
            print("[W2-13 P108] RESUME ignored due to checksum/config mismatch; starting fresh.", flush=True)

    if resumed_payload is not None and resumed_payload.get("step0_grad_audit") and resumed_payload.get("step0_zero_shot_eval"):
        step0_grad_audit = resumed_payload["step0_grad_audit"]
        step0_zero_shot_eval = resumed_payload["step0_zero_shot_eval"]
    else:
        step0_grad_audit = audit_step0_gradient_variance(
            engine=engine,
            samples=samples,
            c_ghost_np=c_ghost_np,
            seed=args.seed,
        )
        print(f"[W2-13 P108] Step-0 Grad Audit: {json.dumps(step0_grad_audit['per_arm'])}", flush=True)

        c_ghost_t_init = torch.from_numpy(c_ghost_np).to(device=engine.device, dtype=torch.float32)
        step0_zero_shot_eval = eval_all_tasks_crn(
            engine=engine,
            arm_name="arm0_vanilla_32d",
            c_ghost_t=c_ghost_t_init,
            tasks=tasks,
            task_descs=task_descs,
            eval_ids=eval_ids,
            max_steps=args.max_steps,
            replan_steps=args.replan_steps,
            num_steps=args.num_steps,
            seed=args.seed,
            zero_real_noise=False,
        )
        del c_ghost_t_init
        print(
            f"[W2-13 P108] Step-0 Zero-Shot Pi0.5-Base -> pooled_sr={step0_zero_shot_eval['pooled_sr_pct']:5.2f}% "
            f"per_task={step0_zero_shot_eval['per_task_sr_pct']} ({step0_zero_shot_eval['elapsed_s']}s)",
            flush=True,
        )

    payload: Dict[str, Any] = {
        "experiment": "W2-13_P108_ISO_SHELL_SFT_TIER1",
        "config": {
            "ckpt_dir": args.ckpt_dir,
            "tasks": tasks,
            "eval_ids": eval_ids,
            "train_pool": train_pool,
            "demos_per_task": args.demos_per_task,
            "max_steps": args.max_steps,
            "action_horizon": args.action_horizon,
            "replan_steps": args.replan_steps,
            "num_steps": args.num_steps,
            "total_steps": args.total_steps,
            "eval_steps": eval_steps,
            "frames_per_step": args.frames_per_step,
            "timesteps_per_frame": args.timesteps_per_frame,
            "effective_batch_size": args.frames_per_step * args.timesteps_per_frame,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "warmup_steps": args.warmup_steps,
            "seed": args.seed,
            "dtype": "torch.float32",
            "arm_execution_order": list(ARM_EXECUTION_ORDER),
        },
        "fp32_integrity": {
            "n_params_checked": int(engine.n_params_checked),
            "n_float_buffers_checked": int(engine.n_float_buffers_checked),
            "all_strict_float32": True,
        },
        "memory_audit": {
            "rss_after_streaming_load_mb": rss_after_load_mb,
            "vram_after_streaming_load_mb": vram_after_load_mb,
        },
        "mw_crn_preflight": mw_crn_preflight,
        "base_checksum_sha256": base_checksum,
        "algebraic_equivalence_max_abs_err": alg_eq_max_err,
        "theoretical_second_moment_profiles": theoretical_second_moment_profiles(4, 32, 1.0),
        "demo_summary": demo_summary,
        "step0_grad_audit": step0_grad_audit,
        "step0_zero_shot_eval": step0_zero_shot_eval,
        "arm_results": dict(resumed_payload.get("arm_results", {})) if resumed_payload is not None else {},
        "fuse1": resumed_payload.get("fuse1") if resumed_payload is not None else None,
        "fuse2_verdict": None,
        "status": "RUNNING",
        "total_elapsed_s": 0.0,
    }
    atomic_write_json(out_path, payload)

    # Execute arms in Fuse-1-aware order: arm0 -> arm3 -> (Fuse 1 check) -> arm1 -> arm2a -> arm2b
    for arm_name in ARM_EXECUTION_ORDER:
        if arm_name in payload["arm_results"] and str(args.total_steps) in payload["arm_results"][arm_name].get(
            "ckpt_evals", {}
        ):
            print(f"[W2-13 P108] RESUME skipping completed arm: {arm_name}", flush=True)
            res = payload["arm_results"][arm_name]
        else:
            res = train_and_eval_one_arm(
                engine=engine,
                arm_name=arm_name,
                base_snap_cpu=base_snap_cpu,
                base_checksum=base_checksum,
                samples=samples,
                c_ghost_np=c_ghost_np,
                tasks=tasks,
                task_descs=task_descs,
                eval_ids=eval_ids,
                total_steps=args.total_steps,
                eval_steps=eval_steps,
                frames_per_step=args.frames_per_step,
                timesteps_per_frame=args.timesteps_per_frame,
                lr=args.lr,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                warmup_steps=args.warmup_steps,
                max_steps=args.max_steps,
                replan_steps=args.replan_steps,
                num_steps=args.num_steps,
                seed=args.seed,
            )
            payload["arm_results"][arm_name] = res
            payload["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
            atomic_write_json(out_path, payload)

        if arm_name == "arm3_ours_isoshell_masked":
            van_srs = {int(k): float(v["pooled_sr_pct"]) for k, v in payload["arm_results"]["arm0_vanilla_32d"]["ckpt_evals"].items()}
            ours_srs = {int(k): float(v["pooled_sr_pct"]) for k, v in res["ckpt_evals"].items()}
            f1 = evaluate_fuse1_vanilla_vs_ours(van_srs, ours_srs, final_step=args.total_steps)
            payload["fuse1"] = f1
            print(f"[W2-13 P108] FUSE 1 RESULT: {json.dumps(f1)}", flush=True)
            if not f1["passed"]:
                payload["status"] = f1["decision"]
                payload["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
                atomic_write_json(out_path, payload)
                print(f"[W2-13 P108] EARLY EXIT ({f1['decision']}) in {payload['total_elapsed_s']}s.", flush=True)
                return
            atomic_write_json(out_path, payload)

    # Full 5-arm Fuse 2 verdict at pre-registered final_step
    final_key = str(args.total_steps)
    final_arm_results = {a: payload["arm_results"][a]["ckpt_evals"][final_key] for a in ALL_ARMS}
    f2 = evaluate_fuse2_verdict(final_arm_results)
    payload["fuse2_verdict"] = f2
    payload["status"] = f2["decision"]
    payload["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    atomic_write_json(out_path, payload)
    print(f"[W2-13 P108] FUSE 2 FINAL VERDICT: {json.dumps(f2['all_arm_sr_pct'])} -> {f2['decision']}", flush=True)
    print(f"[W2-13 P108] DONE in {payload['total_elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
