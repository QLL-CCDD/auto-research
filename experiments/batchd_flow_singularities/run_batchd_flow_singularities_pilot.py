#!/usr/bin/env python3
"""
BATCH-D Pre-Registered Closed-Loop 3D Pilot:
Resolving Contact-Jamming & Bifurcation-Saddle Singularities in Frozen 3B+ Flow VLAs
(`CHAIN-D1: DISSIPATIVE-FLOW-QP` & `CHAIN-D2: BIFURCATION-HYSTERESIS-FLOW`)
====================================================================================
Evaluated in strict `torch.float32`, 100% zero-privilege, paired-CRN on public 3D
`MetaWorld-MT50` (0% RoboDojo!) across TWO distinct 3B+ VLA architectures:
  1) `pi05` : 3.6B `RLinf-Pi05-MetaWorld-SFT` (37-layer adaRMS time modulation, quantile norm)
  2) `pi0`  : 3.3B `RLinf-Pi0-MetaWorld-SFT`  (no adaRMS, 4D proprio state proj, mean_std norm)

Theoretical Provenance (ICML 2026 + L4DC 2026 + WAFR 2026):
  - `SAD-Flower` (ICML'26, arXiv:2511.05355): Test-time virtual control input in flow ODEs.
  - `FMRG` (ICML'26, arXiv:2604.27147): Single-step Flow Map terminal lookahead guidance.
  - `ECO` (L4DC'26 Best Paper, PMLR v331/goertzen26a): Closed-form dissipative projection.
  - `Interactive Contraction` (L4DC'26, PMLR v331/mirzaeedodangeh26a) & `GCS Shortest Walks`
    (WAFR'26, arXiv:2507.10878) & `Tight Assemblies` (WAFR'26, arXiv:2607.17898):
    Parasitic fixed-point breaking along critical contact tangent cones with mode commitment.

Enforces ALL SAC v3.0 Forensic Redlines & Veto 1-7 Guardrails:
  - Veto 1 (Steelman Trivial Opponents on Identical CRN):
      1. `vanilla_stochastic`      : Official SFT default (z_1 ~ N(0,I), K=5, h=5)
      2. `vanilla_zero_k5`         : Deterministic zero-noise ODE (z_1 = 0, K=5, h=5)
      3. `vanilla_zero_k2`         : Few-step deterministic zero-noise ODE (z_1 = 0, K=2, h=5)
      4. `veto1_highfreq_h1`       : 5x-compute every-step visual replanning (z_1 = 0, K=2, h=1)
      5. `veto1_terminal_dir_clip` : Post-ODE terminal directional clipping along same jamming normal n_t
                                     (isolates inner-flow covariance tangent rerouting of CHAIN-D1!)
      6. `veto1_isotropic_stall`   : Random isotropic Gaussian noise held for K_commit chunks upon stall
                                     (isolates antisymmetric Flow-Map principal bifurcation axis of CHAIN-D2!)
      7. `veto1_z_lift_retract`    : 5-line geometric heuristic (+dz lift & micro-retract upon stall)
      8. `chain_d1_dissipative_qp` : Pure CHAIN-D1 (inner-flow Flow-Map unilateral dissipative projection)
      9. `chain_d2_bifurc_hyst`    : Pure CHAIN-D2 (antisymmetric Flow-Map principal axis + hysteresis lock)
     10. `chain_d1_d2_coupled`     : Orthogonal synthesis (inner-flow normal dissipation + tangent-cone
                                     bifurcation hysteresis escape)
  - Veto 2 (Strong 3B+ Backbones Non-Immune):
      Verified in Gate-A0 0-GPU audit: Pi0.5 SFT = 43-51% and Pi0 SFT = 62-66% on MT50.
  - Veto 3 (100% Zero-Privilege Public 3D):
      Controller strictly receives ONLY 3D `eef_pos = obs[:3]` and 1D `grip = obs[3]` plus its own
      previous 4D command. Hard unit test U1 proves bit-exact invariance when `obs[4:39]` is corrupted by +-1e9.
  - Veto 4-7 & 15-Min Gate A Dual Early-Stop:
      Runs pre-registered 16-task (4x4 tier-stratified) x 2 trials = `n=32` CRN pairs first.
      Automatically halts early if best candidate fails to beat `max(vanilla_*)` by >= +6.25 pp
      OR fails to beat `max(veto1_terminal_dir_clip, veto1_isotropic_stall, veto1_z_lift_retract)` (> 0.0 pp).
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
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np

# Pre-registered 4x4 tier-stratified 16-task Gate-A suite from `gate_a0_0gpu_phenomenon_audit.json`
PRE_REGISTERED_GATE_A_16_TASKS = [
    # easy (4)
    "dial-turn-v3",
    "door-lock-v3",
    "drawer-open-v3",
    "faucet-close-v3",
    # medium (4)
    "bin-picking-v3",
    "box-close-v3",
    "coffee-push-v3",
    "peg-insert-side-v3",
    # hard (4)
    "assembly-v3",
    "hand-insert-v3",
    "pick-place-v3",
    "push-back-v3",
    # very_hard (4)
    "disassemble-v3",
    "pick-place-wall-v3",
    "shelf-place-v3",
    "stick-pull-v3",
]

PI05_SFT_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi05_mw_sft"
PI0_SFT_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/checkpoints/pi0_mw_sft"
TOKENIZER_DEFAULT = "/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model"
MW_CFG_DEFAULT = "/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy/metaworld_config.json"
MW_CAM2_POS = [0.75, 0.075, 0.7]
EXTRA_HEAD_PREFIXES = ("value_head.", "noise_head.")
GEMMA_EXPERT_UNUSED_LM_HEAD = "paligemma_with_expert.gemma_expert.lm_head.weight"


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


def atomic_write_json_utf8(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"))
    os.replace(tmp, path)


def extract_zero_priv_proprio(raw_obs: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    SAC Redline / Veto 3 Hardware Firewall:
    Slices ONLY robot's own 3D end-effector position `obs[:3]` and 1D gripper aperture `obs[3]`.
    Completely discards `obs[4:39]` (all object poses and hidden goal coordinates).
    """
    arr = np.asarray(raw_obs, dtype=np.float64)
    assert arr.shape[0] >= 4, f"Expected obs dim >= 4, got {arr.shape}"
    eef_pos = np.array(arr[:3], dtype=np.float64, copy=True)
    grip_val = float(arr[3])
    return eef_pos, grip_val


# =============================================================================
# Core Pure-Math / Control-Theoretic Operators (Zero-Train, 0-GPU Testable)
# =============================================================================
class AffineActionNormalizer:
    """Exact invertible affine mapping between normalized flow space x_0 and physical action a."""

    def __init__(
        self,
        norm_mode: str,
        q01: Optional[np.ndarray] = None,
        q99: Optional[np.ndarray] = None,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
    ) -> None:
        self.norm_mode = str(norm_mode)
        if self.norm_mode == "quantile":
            assert q01 is not None and q99 is not None
            q01_a = np.asarray(q01, dtype=np.float64)
            q99_a = np.asarray(q99, dtype=np.float64)
            span = q99_a - q01_a + 1e-6
            # unnorm = (x + 1)/2 * span + q01 = (0.5 * span) * x + (0.5 * span + q01)
            self.scale = (0.5 * span).astype(np.float64)
            self.bias = (0.5 * span + q01_a).astype(np.float64)
        elif self.norm_mode == "mean_std":
            assert mean is not None and std is not None
            self.scale = (np.asarray(std, dtype=np.float64) + 1e-6).astype(np.float64)
            self.bias = np.asarray(mean, dtype=np.float64).copy()
        else:
            raise ValueError(f"Unsupported norm_mode: {self.norm_mode}")

    def unnormalize(self, x_norm: np.ndarray) -> np.ndarray:
        d = self.scale.shape[0]
        return np.asarray(x_norm[..., :d], dtype=np.float64) * self.scale + self.bias

    def normalize(self, a_phys: np.ndarray) -> np.ndarray:
        d = self.scale.shape[0]
        return (np.asarray(a_phys[..., :d], dtype=np.float64) - self.bias) / self.scale


def project_dissipative_flow_step_np(
    x_t: np.ndarray,
    v_t: np.ndarray,
    t_scalar: float,
    dt_scalar: float,
    normalizer: AffineActionNormalizer,
    jam_normal: Optional[np.ndarray],
    jam_severity: float,
    c_allow_base: float = 0.04,
    flow_gain: float = 0.85,
) -> np.ndarray:
    """
    CHAIN-D1 (`DISSIPATIVE-FLOW-QP`) single-step controlled flow update:
      1. Lookahead terminal action via Euler Flow Map: x0_hat = x_t - t * v_t
      2. Map translation channels [:3] to physical action space a0_hat = U(x0_hat)
      3. Enforce unilateral dissipative barrier along inward jamming normal n_t:
             <n_t, a0_proj[k, :3]> <= c_max = (1 - jam_severity) * c_allow_base
         leaving orthogonal tangent plane (I - n_t n_t^T) 100% untouched!
      4. Map back to normalized space and synthesize minimum-norm virtual velocity control:
             u_t = -(x0_proj - x0_hat) / t
      5. Advance controlled ODE step: x_{t + dt} = x_t + dt * (v_t + gain * u_t).
    When `jam_normal is None`, strictly executes `x_t + dt * v_t` (0.0 bit-exact identity).
    """
    if jam_normal is None or jam_severity <= 0.0 or t_scalar <= 1e-6:
        return x_t + dt_scalar * v_t

    n_hat = np.asarray(jam_normal, dtype=np.float64)
    n_norm = float(np.linalg.norm(n_hat))
    if n_norm < 1e-9:
        return x_t + dt_scalar * v_t
    n_hat = n_hat / n_norm

    x0_hat = x_t - float(t_scalar) * v_t
    a0_hat = normalizer.unnormalize(x0_hat)  # shape (..., H, 4)
    a0_pos = a0_hat[..., :3]

    c_max = float(max(-0.02, (1.0 - float(np.clip(jam_severity, 0.0, 1.0))) * float(c_allow_base)))
    proj_penetration = np.sum(a0_pos * n_hat, axis=-1, keepdims=True)  # (..., H, 1)
    excess = np.maximum(0.0, proj_penetration - c_max)

    if float(np.max(excess)) <= 0.0:
        return x_t + dt_scalar * v_t

    a0_proj = a0_hat.copy()
    a0_proj[..., :3] = a0_pos - excess * n_hat

    x0_proj_4d = normalizer.normalize(a0_proj)
    u_full = np.zeros_like(v_t, dtype=np.float64)
    u_full[..., :3] = -(x0_proj_4d[..., :3] - x0_hat[..., :3]) / float(t_scalar)

    # On final ODE step (t_scalar + dt_scalar == 0), enforce exact terminal barrier (gain=1.0)
    eff_gain = 1.0 if abs(float(t_scalar) + float(dt_scalar)) < 1e-6 else float(flow_gain)
    return x_t + float(dt_scalar) * (v_t + eff_gain * u_full)


def terminal_directional_clip_np(
    chunk_phys: np.ndarray,
    jam_normal: Optional[np.ndarray],
    jam_severity: float,
    c_allow_base: float = 0.04,
) -> np.ndarray:
    """
    Veto-1 Steelman (`veto1_terminal_dir_clip`):
    Applies the EXACT same unilateral directional barrier `<n_t, a[:3]> <= c_max` AFTER ODE
    integration completes at t=0, without inner-flow velocity coupling.
    """
    out = np.asarray(chunk_phys, dtype=np.float64).copy()
    if jam_normal is None or jam_severity <= 0.0:
        return out
    n_hat = np.asarray(jam_normal, dtype=np.float64)
    n_norm = float(np.linalg.norm(n_hat))
    if n_norm < 1e-9:
        return out
    n_hat = n_hat / n_norm
    c_max = float(max(-0.02, (1.0 - float(np.clip(jam_severity, 0.0, 1.0))) * float(c_allow_base)))
    pen = np.sum(out[:, :3] * n_hat, axis=-1, keepdims=True)
    excess = np.maximum(0.0, pen - c_max)
    out[:, :3] = out[:, :3] - excess * n_hat
    return out


def make_orthonormal_antisymmetric_probes(
    horizon: int,
    max_action_dim: int,
    rng_seed: int,
    probe_radius_scale: float = 1.0,
) -> np.ndarray:
    """
    Constructs B=4 zero-mean orthonormal-pair probes {+z1, -z1, +z2, -z2} matched to
    standard Gaussian marginal variance (||z_i||_2 = probe_radius_scale * sqrt(H * D)).
    """
    rng = np.random.RandomState(int(rng_seed) & 0x7FFFFFFF)
    total_d = int(horizon * max_action_dim)
    g1 = rng.randn(total_d).astype(np.float64)
    g1 /= max(1e-12, float(np.linalg.norm(g1)))
    g2 = rng.randn(total_d).astype(np.float64)
    g2 = g2 - float(np.dot(g1, g2)) * g1
    g2 /= max(1e-12, float(np.linalg.norm(g2)))
    target_norm = float(probe_radius_scale) * math.sqrt(float(total_d))
    z1 = (g1 * target_norm).reshape(horizon, max_action_dim)
    z2 = (g2 * target_norm).reshape(horizon, max_action_dim)
    return np.stack([z1, -z1, z2, -z2], axis=0).astype(np.float32)


def select_bifurcation_hysteresis_branch(
    nominal_chunk: np.ndarray,
    probe_chunks: np.ndarray,
    prev_escape_dir: Optional[np.ndarray],
    jam_normal: Optional[np.ndarray] = None,
    hysteresis_weight: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    CHAIN-D2 (`BIFURCATION-HYSTERESIS-FLOW`) mode selection & directional commitment:
      Given nominal zero-noise chunk A_0 (H, 4) and 4 antisymmetric Flow-Map chunks {A_+1, A_-1, A_+2, A_-2}:
      1. Extracts centered displacements delta_m = A_m[:, :3] - A_0[:, :3].
      2. Projects onto tangent cone P_perp = I - n_t n_t^T if jammed (else full R^3),
         and extracts principal bifurcation singular axis u_1 via SVD of antisymmetric differences!
      3. Scores branches by alignment with principal escape subspace + directional hysteresis lock
         with `prev_escape_dir` (preventing +- chattering across replan cycles) + non-penetration bonus.
    """
    a0 = np.asarray(nominal_chunk, dtype=np.float64)
    cands = np.asarray(probe_chunks, dtype=np.float64)  # (4, H, 4)
    deltas = cands[:, :, :3] - a0[None, :, :3]  # (4, H, 3)

    n_hat: Optional[np.ndarray] = None
    if jam_normal is not None and float(np.linalg.norm(jam_normal)) > 1e-9:
        n_hat = np.asarray(jam_normal, dtype=np.float64) / float(np.linalg.norm(jam_normal))
        deltas_tan = deltas - np.sum(deltas * n_hat[None, None, :], axis=-1, keepdims=True) * n_hat[None, None, :]
    else:
        deltas_tan = deltas.copy()

    # Antisymmetric Jacobian directional differences along the two orthogonal latent probes
    d_pair1 = 0.5 * (cands[0, :, :3] - cands[1, :, :3]).reshape(-1)
    d_pair2 = 0.5 * (cands[2, :, :3] - cands[3, :, :3]).reshape(-1)
    J_mat = np.stack([d_pair1, d_pair2], axis=0)  # (2, 3H)
    _, s_vals, vh = np.linalg.svd(J_mat, full_matrices=False)
    u1_flat = vh[0]  # Principal bifurcation axis in R^{3H}

    prev_unit: Optional[np.ndarray] = None
    if prev_escape_dir is not None:
        pn = float(np.linalg.norm(prev_escape_dir))
        if pn > 1e-8:
            prev_unit = np.asarray(prev_escape_dir, dtype=np.float64).reshape(-1) / pn

    best_idx = 0
    best_score = -1e18
    tan_norms = []
    for m in range(cands.shape[0]):
        dt_flat = deltas_tan[m].reshape(-1)
        tan_mag = float(np.linalg.norm(dt_flat))
        tan_norms.append(tan_mag)
        d_raw_flat = deltas[m].reshape(-1)
        d_raw_norm = float(np.linalg.norm(d_raw_flat))

        # Alignment magnitude with principal singular axis u_1
        prin_proj = abs(float(np.dot(dt_flat, u1_flat)))

        # Directional hysteresis bonus (locks sign across consecutive replans)
        hyst_cos = 0.0
        if prev_unit is not None and d_raw_norm > 1e-8:
            hyst_cos = float(np.dot(d_raw_flat / d_raw_norm, prev_unit))

        # Slight relief away from inward jamming normal if jammed
        relief = 0.0
        if n_hat is not None:
            relief = float(-np.mean(np.sum(deltas[m] * n_hat[None, :], axis=-1)))

        score = prin_proj + float(hysteresis_weight) * max(tan_mag, 1e-4) * hyst_cos + 0.25 * relief
        if score > best_score:
            best_score = score
            best_idx = m

    chosen = cands[best_idx].copy()
    new_escape_dir = (chosen[:, :3] - a0[:, :3]).copy()
    diag = {
        "chosen_branch": float(best_idx),
        "sv1_bifurcation": float(s_vals[0]) if len(s_vals) > 0 else 0.0,
        "sv2_bifurcation": float(s_vals[1]) if len(s_vals) > 1 else 0.0,
        "mean_tan_dispersion": float(np.mean(tan_norms)),
    }
    return chosen, new_escape_dir, diag


class SingularityFlowController:
    """
    100% Zero-Privileged Closed-Loop Singularity Detector & Hysteresis State Machine.
    Consumes ONLY (eef_pos_3d, grip_1d, own_cmd_4d). Never touches environment/object state.
    """

    def __init__(
        self,
        replan_steps: int = 5,
        stall_window_steps: int = 15,
        stall_disp_thresh_m: float = 0.0075,
        grip_active_thresh: float = 0.04,
        min_cmd_disp_m: float = 0.0080,
        jam_ratio_thresh: float = 0.35,
        commit_chunks: int = 3,
        nominal_step_gain_m: float = 0.010,
    ) -> None:
        self.replan_steps = int(replan_steps)
        self.stall_window_steps = int(stall_window_steps)
        self.stall_disp_thresh_m = float(stall_disp_thresh_m)
        self.grip_active_thresh = float(grip_active_thresh)
        self.min_cmd_disp_m = float(min_cmd_disp_m)
        self.jam_ratio_thresh = float(jam_ratio_thresh)
        self.commit_chunks = int(commit_chunks)
        self.init_step_gain_m = float(nominal_step_gain_m)
        self.reset()

    def reset(self, init_eef: Optional[np.ndarray] = None, init_grip: float = 0.0) -> None:
        self.step_gain_hat = self.init_step_gain_m
        self.pos_hist: deque[np.ndarray] = deque(maxlen=self.stall_window_steps + 1)
        self.grip_hist: deque[float] = deque(maxlen=self.stall_window_steps + 1)
        if init_eef is not None:
            self.pos_hist.append(np.array(init_eef, dtype=np.float64, copy=True))
            self.grip_hist.append(float(init_grip))
        self.chunk_start_pos: Optional[np.ndarray] = (
            np.array(init_eef, dtype=np.float64, copy=True) if init_eef is not None else None
        )
        self.chunk_cmd_sum = np.zeros(3, dtype=np.float64)
        self.chunk_steps = 0

        self.jammed = False
        self.jam_normal: Optional[np.ndarray] = None
        self.jam_severity = 0.0
        self.stagnant = False
        self.commit_left = 0
        self.escape_dir: Optional[np.ndarray] = None
        self.held_iso_noise: Optional[np.ndarray] = None

        self.jam_triggers = 0
        self.stall_triggers = 0

    def start_new_chunk(self, curr_eef: np.ndarray) -> None:
        self.chunk_start_pos = np.array(curr_eef, dtype=np.float64, copy=True)
        self.chunk_cmd_sum = np.zeros(3, dtype=np.float64)
        self.chunk_steps = 0

    def observe_step(
        self,
        eef_prev: np.ndarray,
        eef_curr: np.ndarray,
        grip_curr: float,
        cmd_act_4d: np.ndarray,
    ) -> None:
        p0 = np.asarray(eef_prev, dtype=np.float64)
        p1 = np.asarray(eef_curr, dtype=np.float64)
        act3 = np.clip(np.asarray(cmd_act_4d[:3], dtype=np.float64), -1.0, 1.0)

        act_norm = float(np.linalg.norm(act3))
        real_step = float(np.linalg.norm(p1 - p0))
        # Self-calibrate free-space step gain from non-stalled motion
        if act_norm > 0.20 and real_step > 0.0015:
            inst_gain = float(np.clip(real_step / act_norm, 0.004, 0.025))
            if inst_gain > self.step_gain_hat:
                self.step_gain_hat = 0.80 * self.step_gain_hat + 0.20 * inst_gain
            else:
                self.step_gain_hat = 0.96 * self.step_gain_hat + 0.04 * inst_gain

        if self.chunk_start_pos is None:
            self.chunk_start_pos = p0.copy()
        self.chunk_cmd_sum += act3
        self.chunk_steps += 1

        self.pos_hist.append(p1.copy())
        self.grip_hist.append(float(grip_curr))

    def evaluate_at_replan(self, curr_eef: np.ndarray) -> Tuple[bool, Optional[np.ndarray], float, bool]:
        """Evaluates jamming residual & stagnation predicate right before generating a new chunk."""
        p_now = np.asarray(curr_eef, dtype=np.float64)

        # 1. Chunk-level Jamming / Windup Residual Detection (for CHAIN-D1)
        self.jammed = False
        self.jam_normal = None
        self.jam_severity = 0.0
        if self.chunk_start_pos is not None and self.chunk_steps > 0:
            dp_cmd = self.step_gain_hat * self.chunk_cmd_sum
            dp_real = p_now - self.chunk_start_pos
            cmd_mag = float(np.linalg.norm(dp_cmd))
            real_mag = float(np.linalg.norm(dp_real))
            residual = dp_cmd - dp_real
            if cmd_mag >= self.min_cmd_disp_m:
                ratio = real_mag / (cmd_mag + 1e-9)
                if ratio < self.jam_ratio_thresh and float(np.dot(dp_cmd, residual)) > 0.0:
                    res_norm = float(np.linalg.norm(residual))
                    if res_norm > 1e-8:
                        self.jammed = True
                        self.jam_normal = (residual / res_norm).copy()
                        self.jam_severity = float(np.clip(1.0 - ratio, 0.0, 1.0))
                        self.jam_triggers += 1

        # 2. Sliding-window Parasitic Fixed-Point Stagnation Detection (for CHAIN-D2)
        raw_stall = False
        window_disp = 1.0
        if len(self.pos_hist) >= self.stall_window_steps + 1:
            window_disp = float(np.linalg.norm(self.pos_hist[-1] - self.pos_hist[0]))
            grip_delta = abs(float(self.grip_hist[-1]) - float(self.grip_hist[0]))
            # Gripper-Actuation Dwell Guard (U6): do NOT trigger during active gripper opening/closing!
            if window_disp < self.stall_disp_thresh_m and grip_delta < self.grip_active_thresh:
                raw_stall = True

        # Unlock-on-Escape Guard (U7): clear commitment immediately once robot escapes stall basin
        if self.commit_left > 0 and len(self.pos_hist) >= self.stall_window_steps + 1:
            if window_disp >= 1.8 * self.stall_disp_thresh_m:
                self.commit_left = 0
                self.escape_dir = None
                self.held_iso_noise = None

        if raw_stall:
            self.stagnant = True
            self.commit_left = self.commit_chunks
            self.stall_triggers += 1
        elif self.commit_left > 0:
            self.stagnant = True
            self.commit_left -= 1
            if self.commit_left == 0:
                self.escape_dir = None
                self.held_iso_noise = None
        else:
            self.stagnant = False
            self.escape_dir = None
            self.held_iso_noise = None

        return self.jammed, self.jam_normal, self.jam_severity, self.stagnant


# =============================================================================
# 0-GPU Mathematical & Physical Invariant Unit Tests (U1 - U8)
# =============================================================================
def run_unit_tests() -> None:
    # U1: Veto-3 Zero-Privilege Blindness Firewall
    base_obs = np.zeros(39, dtype=np.float64)
    base_obs[:4] = [0.05, 0.55, 0.18, 0.85]
    corrupted_obs = base_obs.copy()
    rng = np.random.RandomState(42)
    corrupted_obs[4:] = 1e9 * rng.randn(35)
    p_a, g_a = extract_zero_priv_proprio(base_obs)
    p_b, g_b = extract_zero_priv_proprio(corrupted_obs)
    assert np.array_equal(p_a, p_b) and g_a == g_b, "U1 failed: leaked non-proprioceptive obs!"

    # U2: Free-Space Bit-Exact Identity (0.0 diff when unjammed)
    norm_q = AffineActionNormalizer(
        "quantile",
        q01=np.array([-1.0, -1.0, -1.0, -1.0]),
        q99=np.array([1.0, 1.0, 1.0, 1.0]),
    )
    x_t = rng.randn(1, 5, 32).astype(np.float64)
    v_t = rng.randn(1, 5, 32).astype(np.float64)
    x_nom = x_t + (-0.2) * v_t
    x_d1_free = project_dissipative_flow_step_np(
        x_t, v_t, t_scalar=0.6, dt_scalar=-0.2, normalizer=norm_q, jam_normal=None, jam_severity=0.0
    )
    assert float(np.max(np.abs(x_nom - x_d1_free))) == 0.0, "U2 failed: non-zero diff in free space!"

    # U3: Invertible Affine Normalizer & Terminal Barrier Boundary Identity (both quantile & mean_std)
    for nm, kw in [
        ("quantile", {"q01": [-0.8, -0.9, -0.7, -1.0], "q99": [0.9, 0.8, 1.0, 1.0]}),
        ("mean_std", {"mean": [0.05, -0.03, 0.02, 0.1], "std": [0.42, 0.38, 0.51, 0.65]}),
    ]:
        nrm = AffineActionNormalizer(nm, **kw)
        a_test = rng.uniform(-0.8, 0.8, size=(5, 4))
        rt_err = float(np.max(np.abs(nrm.unnormalize(nrm.normalize(a_test)) - a_test)))
        assert rt_err < 1e-11, f"U3 normalizer roundtrip error {rt_err} on {nm}"

        # Final ODE step t=0.2, dt=-0.2 -> t_next=0.0 must satisfy <n_hat, a0_proj[:3]> <= c_max
        n_wall = np.array([0.0, 0.0, -1.0])  # Pushing downward into hard table
        x_last = np.zeros((1, 5, 32), dtype=np.float64)
        # Construct v_last so nominal terminal action pushes strongly into -z (a_z = -0.9)
        a_des = np.tile(np.array([0.3, -0.2, -0.9, 1.0]), (1, 5, 1))
        x0_des = np.zeros((1, 5, 32), dtype=np.float64)
        x0_des[..., :4] = nrm.normalize(a_des)
        v_last = (x_last - x0_des) / 0.2
        x0_out = project_dissipative_flow_step_np(
            x_last, v_last, t_scalar=0.2, dt_scalar=-0.2, normalizer=nrm,
            jam_normal=n_wall, jam_severity=0.80, c_allow_base=0.05,
        )
        a0_out = nrm.unnormalize(x0_out)[0]
        c_max_exp = (1.0 - 0.80) * 0.05
        pen_after = np.sum(a0_out[:, :3] * n_wall, axis=-1)
        assert float(np.max(pen_after)) <= c_max_exp + 1e-9, f"U3 barrier violated: {pen_after} > {c_max_exp}"
        # Orthogonal tangent XY components must remain 100% intact
        assert np.allclose(a0_out[:, :2], a_des[0, :, :2], atol=1e-9), "U3 tangent components distorted!"

    # U4: Inner-Flow Coupling Rerouting vs Veto-1 Terminal Directional Clip
    # Coupled vector field: when downward -z penetration is damped at intermediate step t=0.5,
    # learned contact manifold induces lateral +x slide into hole: v_x(x_t) = -0.8 * (1 + x_{t,z}).
    def coupled_velocity(xt: np.ndarray, t_val: float) -> np.ndarray:
        v = np.zeros_like(xt)
        # Nominal tries to push -z (v_z = +0.9 so x_0 = x_1 - v_z = -0.9)
        v[..., 2] = 0.90
        # Lateral x velocity couples to intermediate z state (less -z penetration -> stronger +x slide)
        v[..., 0] = -0.80 * (0.45 + xt[..., 2]) if t_val < 0.9 else 0.0
        return v

    n_down = np.array([0.0, 0.0, -1.0])
    # Veto-1 Terminal Clip: runs 2-step free ODE then clips -z
    x_tc = np.zeros((1, 5, 32), dtype=np.float64)
    for s_idx in range(2):
        tv = 1.0 - 0.5 * s_idx
        x_tc = x_tc - 0.5 * coupled_velocity(x_tc, tv)
    a_tc = terminal_directional_clip_np(norm_q.unnormalize(x_tc)[0], n_down, jam_severity=0.9, c_allow_base=0.04)

    # CHAIN-D1 Inner-Flow QP: projects at s=0 (t=1.0) so s=1 (t=0.5) sees damped z and reroutes into +x!
    x_qp = np.zeros((1, 5, 32), dtype=np.float64)
    for s_idx in range(2):
        tv = 1.0 - 0.5 * s_idx
        x_qp = project_dissipative_flow_step_np(
            x_qp, coupled_velocity(x_qp, tv), t_scalar=tv, dt_scalar=-0.5,
            normalizer=norm_q, jam_normal=n_down, jam_severity=0.9, c_allow_base=0.04, flow_gain=0.9,
        )
    a_qp = norm_q.unnormalize(x_qp)[0]
    assert abs(float(a_tc[0, 0])) < 1e-6 and float(a_qp[0, 0]) > 0.15, (
        f"U4 failed: terminal_clip x={a_tc[0,0]:.4f}, chain_d1 x={a_qp[0,0]:.4f}"
    )

    # U5: Closed-Loop Symmetric Bifurcation Saddle Deadlock vs Hysteresis Escape
    # Obstacle at y=0; bimodal flow map outputs y-velocity = tanh(2.5 * z_probe_y) (zero at z=0!).
    nom_saddle = np.zeros((5, 4), dtype=np.float64)
    probes_4 = np.zeros((4, 5, 4), dtype=np.float64)
    probes_4[0, :, 1] = +0.65  # +y bypass branch
    probes_4[1, :, 1] = -0.65  # -y bypass branch
    probes_4[2, :, 0] = +0.05  # minor x mode
    probes_4[3, :, 0] = -0.05
    y_det = 0.0
    y_hyst = 0.0
    esc_mem: Optional[np.ndarray] = None
    for _ in range(3):
        y_det += float(np.sum(nom_saddle[:, 1])) * 0.01
        chosen_c, esc_mem, diag = select_bifurcation_hysteresis_branch(nom_saddle, probes_4, esc_mem)
        # Flip probe ordering on next step to verify hysteresis locks same physical sign!
        probes_4 = probes_4[[1, 0, 3, 2]]
        y_hyst += float(np.sum(chosen_c[:, 1])) * 0.01
    assert abs(y_det) == 0.0 and abs(y_hyst) > 0.09, f"U5 failed: y_det={y_det}, y_hyst={y_hyst}"

    # U6: Gripper-Actuation Dwell Guard (no false stall while closing gripper!)
    ctrl = SingularityFlowController(replan_steps=5, stall_window_steps=10, stall_disp_thresh_m=0.008)
    p_fix = np.array([0.1, 0.5, 0.15])
    ctrl.reset(p_fix, init_grip=0.90)
    for i in range(10):
        ctrl.observe_step(p_fix, p_fix, grip_curr=0.90 - 0.08 * (i + 1), cmd_act_4d=np.array([0.0, 0.0, 0.0, 1.0]))
    _, _, _, stag_grip = ctrl.evaluate_at_replan(p_fix)
    assert not stag_grip, "U6 failed: triggered false stall during active gripper closure!"

    # U7: Jamming Detection + Stagnation Trigger + Unlock-on-Escape
    ctrl2 = SingularityFlowController(replan_steps=5, stall_window_steps=10, stall_disp_thresh_m=0.008, commit_chunks=3)
    ctrl2.reset(p_fix, init_grip=0.20)
    ctrl2.start_new_chunk(p_fix)
    for _ in range(5):
        ctrl2.observe_step(p_fix, p_fix, grip_curr=0.20, cmd_act_4d=np.array([0.0, 0.0, -0.8, 1.0]))
    for _ in range(5):
        ctrl2.observe_step(p_fix, p_fix, grip_curr=0.20, cmd_act_4d=np.array([0.0, 0.0, -0.8, 1.0]))
    jammed, j_norm, j_sev, stag = ctrl2.evaluate_at_replan(p_fix)
    assert jammed and j_norm is not None and j_norm[2] < -0.99 and j_sev > 0.95 and stag, "U7 jam/stall failed!"
    # Simulate successful escape (moved 3 cm in +x)
    p_esc = p_fix.copy()
    for _ in range(10):
        p_next = p_esc + np.array([0.004, 0.0, 0.0])
        ctrl2.observe_step(p_esc, p_next, grip_curr=0.20, cmd_act_4d=np.array([0.4, 0.0, 0.0, 1.0]))
        p_esc = p_next
    _, _, _, stag_after = ctrl2.evaluate_at_replan(p_esc)
    assert not stag_after and ctrl2.commit_left == 0, "U7 unlock-on-escape failed!"

    # U8: Exact Two-Sided McNemar Verification
    assert exact_mcnemar_two_sided(0, 0) == 1.0
    assert abs(exact_mcnemar_two_sided(8, 0) - (2.0 / 256.0)) < 1e-12
    assert abs(exact_mcnemar_two_sided(4, 4) - 1.0) < 1e-12

    print(
        "[UNIT_TEST PASS] All 8/8 mathematical & SAC forensic redline unit tests passed: "
        "U1(ZeroPrivFirewall=0.0) U2(FreeSpaceBitExact=0.0) U3(AffineBarrierIdentity<1e-11) "
        f"U4(InnerFlowTangentReroute={a_qp[0,0]:.3f}>0.0) U5(SaddleHysteresisEscape={abs(y_hyst):.3f}m) "
        "U6(GripperDwellGuard=OK) U7(JamAndUnlockOnEscape=OK) U8(ExactMcNemar=OK)"
    )


# =============================================================================
# Unified Strict-FP32 Dual-Backbone MetaWorld Engine (3.6B Pi0.5 & 3.3B Pi0)
# =============================================================================
class UnifiedMetaWorldFlowEngine:
    """
    Supports BOTH 3.6B `pi05` and 3.3B `pi0` official RLinf MetaWorld SFT checkpoints
    in strict `torch.float32`, exposing white-box controlled ODE & antisymmetric Flow-Map probing
    while reusing single-pass VLM `past_key_values` (`batch_size=1` for bit-exact FP32 parity).
    """

    def __init__(
        self,
        arch: str,
        ckpt_dir: str,
        tokenizer_path: str = TOKENIZER_DEFAULT,
        action_horizon: int = 5,
        num_steps: int = 5,
        device: str = "cuda",
    ) -> None:
        import cv2
        import sentencepiece as spm
        import torch
        from safetensors.torch import load_file as safetensors_load_file

        self.cv2 = cv2
        self.torch = torch
        self.arch = str(arch).lower()
        assert self.arch in ("pi05", "pi0"), f"Unsupported arch: {arch}"
        self.ckpt_dir = pathlib.Path(ckpt_dir)
        self.resize_size = 224
        self.action_horizon = int(action_horizon)
        self.num_steps = int(num_steps)
        self.action_dim = 4
        self.max_action_dim = 32
        self.state_dim = 4
        self.max_state_dim = 32
        self.device = torch.device(device)

        if self.arch == "pi05":
            from lerobot.policies.pi05.modeling_pi05 import (
                PI05Policy,
                make_att_2d_masks,
                prepare_attention_masks_4d,
            )

            self.max_token_len = 200
            self.norm_mode = "quantile"
            self._make_att_2d = make_att_2d_masks
            self._prep_att_4d = prepare_attention_masks_4d
            cfg = PI05Policy.config_class.from_pretrained(str(self.ckpt_dir))
            cfg.device = str(self.device)
            cfg.dtype = "float32"
            cfg.chunk_size = self.action_horizon
            self.policy = PI05Policy(cfg)
        else:
            from lerobot.policies.pi0.configuration_pi0 import PI0Config
            from lerobot.policies.pi0.modeling_pi0 import (
                PI0Policy,
                make_att_2d_masks,
                prepare_attention_masks_4d,
            )

            self.max_token_len = 48
            self.norm_mode = "mean_std"
            self._make_att_2d = make_att_2d_masks
            self._prep_att_4d = prepare_attention_masks_4d
            cfg_dict = json.loads((self.ckpt_dir / "config.json").read_text(encoding="utf-8"))
            allowed = set(PI0Config.__dataclass_fields__.keys())
            clean_cfg = {k: v for k, v in cfg_dict.items() if k in allowed}
            clean_cfg["device"] = str(self.device)
            clean_cfg["dtype"] = "float32"
            clean_cfg["chunk_size"] = self.action_horizon
            clean_cfg["n_action_steps"] = self.action_horizon
            cfg = PI0Config(**clean_cfg)
            self.policy = PI0Policy(cfg)

        # Load safetensors (single or sharded) & verify strict actor lineage keys
        single = self.ckpt_dir / "model.safetensors"
        if single.exists():
            raw_sd = safetensors_load_file(str(single), device="cpu")
        else:
            shards = sorted(self.ckpt_dir.glob("model-*-of-*.safetensors"))
            assert shards, f"No safetensors found in {self.ckpt_dir}"
            raw_sd = {}
            for sh in shards:
                raw_sd.update(safetensors_load_file(str(sh), device="cpu"))

        actor_sd = {}
        for k, v in raw_sd.items():
            if k.startswith(EXTRA_HEAD_PREFIXES):
                continue
            actor_sd[k] = v.to(dtype=torch.float32)
        del raw_sd

        embed_k = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        lm_k = "paligemma_with_expert.paligemma.lm_head.weight"
        if embed_k not in actor_sd and lm_k in actor_sd:
            actor_sd[embed_k] = actor_sd[lm_k].clone()
        elif lm_k not in actor_sd and embed_k in actor_sd:
            actor_sd[lm_k] = actor_sd[embed_k].clone()

        model_keys = set(self.policy.model.state_dict().keys())
        illegal_missing = [k for k in sorted(model_keys - set(actor_sd.keys())) if k != GEMMA_EXPERT_UNUSED_LM_HEAD]
        illegal_unexp = [k for k in sorted(set(actor_sd.keys()) - model_keys) if k != GEMMA_EXPERT_UNUSED_LM_HEAD]
        if illegal_missing or illegal_unexp:
            raise RuntimeError(f"Key mismatch ({self.arch}): missing={illegal_missing[:5]}, unexp={illegal_unexp[:5]}")

        self.policy.model.load_state_dict({k: v for k, v in actor_sd.items() if k in model_keys}, strict=False)
        self.policy.to(device=self.device, dtype=torch.float32).eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)
            assert p.dtype == torch.float32, f"Non-FP32 tensor detected: {p.dtype}"
        del actor_sd
        gc.collect()

        self.model = self.policy.model
        self.model.config.chunk_size = self.action_horizon
        self._sp = spm.SentencePieceProcessor(model_file=tokenizer_path)

        ns_bytes = (self.ckpt_dir / "norm_stats.json").read_bytes()
        self.norm_stats_sha256 = hashlib.sha256(ns_bytes).hexdigest()
        ns = json.loads(ns_bytes.decode("utf-8"))["norm_stats"]

        self.normalizer = AffineActionNormalizer(
            norm_mode=self.norm_mode,
            q01=np.asarray(ns["actions"]["q01"][: self.action_dim], dtype=np.float64),
            q99=np.asarray(ns["actions"]["q99"][: self.action_dim], dtype=np.float64),
            mean=np.asarray(ns["actions"]["mean"][: self.action_dim], dtype=np.float64),
            std=np.asarray(ns["actions"]["std"][: self.action_dim], dtype=np.float64),
        )
        if "state" in ns:
            self._st_mean = torch.tensor(ns["state"]["mean"][:4], dtype=torch.float32, device=self.device)
            self._st_std = torch.tensor(ns["state"]["std"][:4], dtype=torch.float32, device=self.device)
            self._st_q01 = torch.tensor(ns["state"]["q01"][:4], dtype=torch.float32, device=self.device)
            self._st_q99 = torch.tensor(ns["state"]["q99"][:4], dtype=torch.float32, device=self.device)

    def _tokenize(self, prompt: str):
        torch = self.torch
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        toks = list(self._sp.encode(cleaned, add_bos=True)) + list(self._sp.encode("\n"))
        n = len(toks)
        if n < self.max_token_len:
            mask = [True] * n + [False] * (self.max_token_len - n)
            toks = toks + [0] * (self.max_token_len - n)
        else:
            toks = toks[: self.max_token_len]
            mask = [True] * self.max_token_len
        return (
            torch.tensor([toks], dtype=torch.long, device=self.device),
            torch.tensor([mask], dtype=torch.bool, device=self.device),
        )

    def _encode_proprio_state_4d(self, eef_pos_3d: np.ndarray, grip_1d: float):
        torch = self.torch
        s4 = torch.tensor(
            [float(eef_pos_3d[0]), float(eef_pos_3d[1]), float(eef_pos_3d[2]), float(grip_1d)],
            dtype=torch.float32,
            device=self.device,
        )
        if self.norm_mode == "mean_std":
            sn = (s4 - self._st_mean) / (self._st_std + 1e-6)
        else:
            sn = (s4 - self._st_q01) / (self._st_q99 - self._st_q01 + 1e-6) * 2.0 - 1.0
        out = torch.zeros((1, self.max_state_dim), dtype=torch.float32, device=self.device)
        out[0, :4] = sn
        return out

    def encode_vlm_prefix(self, img_hwc: np.ndarray, eef_pos_3d: np.ndarray, grip_1d: float, prompt: str):
        torch = self.torch
        with torch.no_grad():
            img = self.cv2.resize(img_hwc, (self.resize_size, self.resize_size), interpolation=self.cv2.INTER_LINEAR)
            t_img = (
                torch.from_numpy(np.ascontiguousarray(img))
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device, dtype=torch.float32)
                / 255.0
                * 2.0
                - 1.0
            )
            t_pad = torch.ones_like(t_img) * -1.0
            images = [t_img, t_pad, t_pad]
            img_masks = [
                torch.ones(1, dtype=torch.bool, device=self.device),
                torch.zeros(1, dtype=torch.bool, device=self.device),
                torch.zeros(1, dtype=torch.bool, device=self.device),
            ]
            lang_tokens, lang_masks = self._tokenize(prompt)
            state_32 = self._encode_proprio_state_4d(eef_pos_3d, grip_1d) if self.arch == "pi0" else None

            prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.embed_prefix(
                images, img_masks, lang_tokens, lang_masks
            )
            att2d = self._make_att_2d(prefix_pad_masks, prefix_att_masks)
            pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            att4d = self._prep_att_4d(att2d)
            self.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
            _, pkv = self.model.paligemma_with_expert.forward(
                attention_mask=att4d,
                position_ids=pos_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
            )
            return prefix_pad_masks, pkv, state_32

    def integrate_flow_single(
        self,
        prefix_pad_masks: Any,
        pkv: Any,
        state_32: Any,
        x_init_1hd: Any,
        k_steps: int,
        dissipative_qp: bool = False,
        jam_normal: Optional[np.ndarray] = None,
        jam_severity: float = 0.0,
    ) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            x = x_init_1hd.clone().to(dtype=torch.float32)
            dt = -1.0 / float(k_steps)
            use_qp = bool(dissipative_qp and jam_normal is not None and jam_severity > 0.0)
            for step in range(k_steps):
                t_val = 1.0 + step * dt
                t_tensor = torch.full((1,), t_val, dtype=torch.float32, device=self.device)
                if self.arch == "pi0":
                    v = self.model.denoise_step(
                        state=state_32,
                        prefix_pad_masks=prefix_pad_masks,
                        past_key_values=pkv,
                        x_t=x,
                        timestep=t_tensor,
                    )
                else:
                    v = self.model.denoise_step(
                        prefix_pad_masks=prefix_pad_masks,
                        past_key_values=pkv,
                        x_t=x,
                        timestep=t_tensor,
                    )
                if not use_qp:
                    x = x + dt * v
                else:
                    x_np = project_dissipative_flow_step_np(
                        x.detach().cpu().numpy().astype(np.float64),
                        v.detach().cpu().numpy().astype(np.float64),
                        t_scalar=t_val,
                        dt_scalar=dt,
                        normalizer=self.normalizer,
                        jam_normal=jam_normal,
                        jam_severity=jam_severity,
                    )
                    x = torch.from_numpy(x_np.astype(np.float32)).to(self.device)
            x_np_final = x[0, :, : self.action_dim].detach().cpu().numpy().astype(np.float64)
            return self.normalizer.unnormalize(x_np_final).astype(np.float32)

    def infer_method_chunk(
        self,
        method: str,
        img_hwc: np.ndarray,
        eef_pos_3d: np.ndarray,
        grip_1d: float,
        prompt: str,
        step_seed: int,
        ctrl: SingularityFlowController,
    ) -> Tuple[np.ndarray, float]:
        torch = self.torch
        t0 = time.perf_counter()
        pad_masks, pkv, state_32 = self.encode_vlm_prefix(img_hwc, eef_pos_3d, grip_1d, prompt)
        shape1 = (1, self.action_horizon, self.max_action_dim)

        # Base ODE step count: use official K=5 for fair 1:1 comparison with SFT/ZeroK5,
        # except explicit K=2 arms (`vanilla_zero_k2`, `veto1_highfreq_h1`).
        k_base = 2 if method in ("vanilla_zero_k2", "veto1_highfreq_h1") else self.num_steps

        if method == "vanilla_stochastic":
            g = torch.Generator(device=self.device).manual_seed(int(step_seed))
            x1 = torch.randn(shape1, generator=g, device=self.device, dtype=torch.float32)
            chunk = self.integrate_flow_single(pad_masks, pkv, state_32, x1, k_steps=k_base)

        elif method in ("vanilla_zero_k5", "vanilla_zero_k2", "veto1_highfreq_h1"):
            x1 = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            chunk = self.integrate_flow_single(pad_masks, pkv, state_32, x1, k_steps=k_base)

        elif method == "veto1_terminal_dir_clip":
            x1 = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            raw_c = self.integrate_flow_single(pad_masks, pkv, state_32, x1, k_steps=k_base)
            chunk = terminal_directional_clip_np(raw_c, ctrl.jam_normal if ctrl.jammed else None, ctrl.jam_severity).astype(np.float32)

        elif method == "veto1_isotropic_stall":
            if ctrl.stagnant:
                if ctrl.held_iso_noise is None:
                    rng = np.random.RandomState(int(step_seed) & 0x7FFFFFFF)
                    ctrl.held_iso_noise = rng.randn(*shape1).astype(np.float32)
                x1 = torch.from_numpy(ctrl.held_iso_noise).to(self.device, dtype=torch.float32)
            else:
                x1 = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            chunk = self.integrate_flow_single(pad_masks, pkv, state_32, x1, k_steps=k_base)

        elif method == "veto1_z_lift_retract":
            x1 = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            chunk = self.integrate_flow_single(pad_masks, pkv, state_32, x1, k_steps=k_base)
            if ctrl.stagnant or ctrl.jammed:
                # 5-line geometric heuristic: lift +z and slightly damp XY
                chunk = chunk.copy()
                chunk[:, 2] = np.clip(chunk[:, 2] + 0.45, -1.0, 1.0)
                chunk[:, :2] = 0.5 * chunk[:, :2]

        elif method == "chain_d1_dissipative_qp":
            x1 = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            chunk = self.integrate_flow_single(
                pad_masks,
                pkv,
                state_32,
                x1,
                k_steps=k_base,
                dissipative_qp=ctrl.jammed,
                jam_normal=ctrl.jam_normal if ctrl.jammed else None,
                jam_severity=ctrl.jam_severity,
            )

        elif method in ("chain_d2_bifurc_hyst", "chain_d1_d2_coupled"):
            use_d1 = bool(method == "chain_d1_d2_coupled" and ctrl.jammed)
            j_norm = ctrl.jam_normal if use_d1 else None
            j_sev = ctrl.jam_severity if use_d1 else 0.0

            x_zero = torch.zeros(shape1, device=self.device, dtype=torch.float32)
            nom_chunk = self.integrate_flow_single(
                pad_masks,
                pkv,
                state_32,
                x_zero,
                k_steps=k_base,
                dissipative_qp=use_d1,
                jam_normal=j_norm,
                jam_severity=j_sev,
            )
            if not ctrl.stagnant:
                chunk = nom_chunk
            else:
                # Reuse VLM `pkv`! Run 4 lightweight 2-step Flow-Map probes on orthonormal antisymmetric seeds
                probes_np = make_orthonormal_antisymmetric_probes(
                    self.action_horizon, self.max_action_dim, rng_seed=step_seed, probe_radius_scale=1.0
                )
                probe_cands = []
                for m in range(4):
                    xm = torch.from_numpy(probes_np[m : m + 1]).to(self.device, dtype=torch.float32)
                    cm = self.integrate_flow_single(
                        pad_masks,
                        pkv,
                        state_32,
                        xm,
                        k_steps=2,
                        dissipative_qp=use_d1,
                        jam_normal=j_norm,
                        jam_severity=j_sev,
                    )
                    probe_cands.append(cm)
                chosen_np, new_esc, _ = select_bifurcation_hysteresis_branch(
                    nominal_chunk=nom_chunk,
                    probe_chunks=np.stack(probe_cands, axis=0),
                    prev_escape_dir=ctrl.escape_dir,
                    jam_normal=ctrl.jam_normal if (method == "chain_d1_d2_coupled" and ctrl.jammed) else None,
                )
                ctrl.escape_dir = new_esc
                chunk = chosen_np.astype(np.float32)
        else:
            raise ValueError(f"Unknown method: {method}")

        ms = (time.perf_counter() - t0) * 1000.0
        return chunk, ms


# =============================================================================
# MetaWorld-MT50 Paired-CRN Closed-Loop Evaluation & Gate-A Dual Fuse
# =============================================================================
def _register_metaworld_once() -> None:
    import metaworld

    if not getattr(metaworld, "_has_registered_mw_envs", False):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*Overriding environment.*already in registry.*")
            metaworld.register_mw_envs()
        metaworld._has_registered_mw_envs = True


def _find_task_wrapper(env: Any) -> Any:
    cur = env
    while cur is not None:
        if hasattr(cur, "tasks") and hasattr(cur, "sample_tasks_on_reset"):
            return cur
        cur = getattr(cur, "env", None)
    return None


def make_mw_env(env_name: str, make_seed: int) -> Any:
    import gymnasium as gym

    _register_metaworld_once()
    random.seed(int(make_seed))
    np.random.seed(int(make_seed))
    env = gym.make(
        "Meta-World/MT1",
        env_name=env_name,
        render_mode="rgb_array",
        camera_id=2,
        disable_env_checker=True,
        seed=int(make_seed),
    )
    env.unwrapped.model.cam_pos[2] = MW_CAM2_POS
    tw = _find_task_wrapper(env)
    if tw is not None:
        tw.sample_tasks_on_reset = False
    return env


def reset_mw_crn(env: Any, trial_id: int, ep_seed: int) -> np.ndarray:
    random.seed(int(ep_seed))
    np.random.seed(int(ep_seed))
    tw = _find_task_wrapper(env)
    assert tw is not None and len(tw.tasks) > 0
    tw.sample_tasks_on_reset = False
    env.unwrapped.set_task(tw.tasks[int(trial_id) % len(tw.tasks)])
    obs, _ = env.reset(seed=int(ep_seed))
    dummy = np.zeros(4, dtype=np.float32)
    for _ in range(15):
        obs, _, _, _, _ = env.step(dummy)
    return np.asarray(obs, dtype=np.float64)


def run_step0_preflight(engine: UnifiedMetaWorldFlowEngine) -> Dict[str, Any]:
    """
    SAC §13.1 Step-0 30s Preflight:
      Verifies strict FP32 weights, free-space `max_abs_diff == 0.0` parity between
      `vanilla_zero_k5` and `{chain_d1, chain_d2, chain_d1_d2_coupled}`, and peak VRAM < 46 GiB.
    """
    torch = engine.torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(engine.device)

    dummy_img = np.full((224, 224, 3), 127, dtype=np.uint8)
    p0 = np.array([0.0, 0.60, 0.20], dtype=np.float64)
    g0 = 0.50
    ctrl = SingularityFlowController(replan_steps=engine.action_horizon)
    ctrl.reset(p0, g0)

    c_van, _ = engine.infer_method_chunk("vanilla_zero_k5", dummy_img, p0, g0, "Pick up a nut", 123, ctrl)
    c_d1, _ = engine.infer_method_chunk("chain_d1_dissipative_qp", dummy_img, p0, g0, "Pick up a nut", 123, ctrl)
    c_d2, _ = engine.infer_method_chunk("chain_d2_bifurc_hyst", dummy_img, p0, g0, "Pick up a nut", 123, ctrl)
    c_d12, _ = engine.infer_method_chunk("chain_d1_d2_coupled", dummy_img, p0, g0, "Pick up a nut", 123, ctrl)

    diff_d1 = float(np.max(np.abs(c_van - c_d1)))
    diff_d2 = float(np.max(np.abs(c_van - c_d2)))
    diff_d12 = float(np.max(np.abs(c_van - c_d12)))
    assert diff_d1 == 0.0 and diff_d2 == 0.0 and diff_d12 == 0.0, (
        f"Preflight bit-exact parity failed: d1={diff_d1}, d2={diff_d2}, d12={diff_d12}"
    )

    peak_mib = (
        round(float(torch.cuda.max_memory_allocated(engine.device)) / (1024.0 * 1024.0), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    assert peak_mib < 46000.0, f"Peak VRAM {peak_mib} MiB exceeds L40S 46 GiB guard!"
    info = {
        "arch": engine.arch,
        "dtype": "torch.float32",
        "norm_stats_sha256": engine.norm_stats_sha256,
        "free_space_max_abs_diff_d1": diff_d1,
        "free_space_max_abs_diff_d2": diff_d2,
        "free_space_max_abs_diff_d12": diff_d12,
        "peak_vram_mib": peak_mib,
    }
    print(f"[PREFLIGHT PASS] arch={engine.arch} | FP32 | free_space_diff=0.0 | peak_VRAM={peak_mib} MiB", flush=True)
    return info


def eval_arm(
    engine: UnifiedMetaWorldFlowEngine,
    method: str,
    task_list: List[str],
    task_descriptions: Dict[str, str],
    task_to_tier: Dict[str, str],
    trials_per_task: int,
    max_steps: int,
    nominal_replan_steps: int,
    seed: int,
) -> Dict[str, Any]:
    h_exec = 1 if method == "veto1_highfreq_h1" else int(nominal_replan_steps)
    episodes: List[Dict[str, Any]] = []
    t_arm0 = time.perf_counter()

    for env_name in task_list:
        prompt = task_descriptions[env_name]
        mk_seed = stable_seed(seed, "mw_make", env_name)
        env = make_mw_env(env_name, make_seed=mk_seed)
        try:
            for trial_id in range(trials_per_task):
                ep_seed = stable_seed(seed, "mw_reset", env_name, trial_id)
                raw_obs = reset_mw_crn(env, trial_id=trial_id, ep_seed=ep_seed)
                eef_curr, grip_curr = extract_zero_priv_proprio(raw_obs)

                ctrl = SingularityFlowController(replan_steps=h_exec)
                ctrl.reset(init_eef=eef_curr, init_grip=grip_curr)

                success = False
                steps = 0
                chunk: Optional[np.ndarray] = None
                ptr = 0
                replan_idx = 0
                infer_calls = 0
                infer_ms_sum = 0.0

                while steps < max_steps:
                    if chunk is None or ptr >= h_exec:
                        if replan_idx > 0:
                            ctrl.evaluate_at_replan(eef_curr)
                        ctrl.start_new_chunk(eef_curr)

                        img = np.ascontiguousarray(env.render()[::-1, ::-1])
                        step_seed = stable_seed(seed, "flow_noise", env_name, trial_id, replan_idx)
                        chunk, ms = engine.infer_method_chunk(
                            method=method,
                            img_hwc=img,
                            eef_pos_3d=eef_curr,
                            grip_1d=grip_curr,
                            prompt=prompt,
                            step_seed=step_seed,
                            ctrl=ctrl,
                        )
                        ptr = 0
                        replan_idx += 1
                        infer_calls += 1
                        infer_ms_sum += ms

                    act = np.asarray(chunk[ptr], dtype=np.float32).copy()
                    ptr += 1
                    eef_prev = eef_curr
                    raw_obs, _, terminated, truncated, info = env.step(act)
                    eef_curr, grip_curr = extract_zero_priv_proprio(raw_obs)
                    ctrl.observe_step(eef_prev, eef_curr, grip_curr, act)
                    steps += 1

                    if bool(info.get("success", 0)):
                        success = True
                        break
                    if terminated or truncated:
                        break

                episodes.append(
                    {
                        "ep_key": f"{env_name}|t{trial_id:02d}",
                        "env_name": env_name,
                        "tier": task_to_tier.get(env_name, "unknown"),
                        "trial_id": int(trial_id),
                        "ep_seed": int(ep_seed),
                        "success": bool(success),
                        "steps": int(steps),
                        "infer_calls": int(infer_calls),
                        "infer_ms_total": round(float(infer_ms_sum), 2),
                        "jam_triggers": int(ctrl.jam_triggers),
                        "stall_triggers": int(ctrl.stall_triggers),
                    }
                )
        finally:
            env.close()

    n = len(episodes)
    succ = sum(int(e["success"]) for e in episodes)
    sr_pct = round(100.0 * succ / max(1, n), 2)
    by_tier: Dict[str, Any] = {}
    for tier in ("easy", "medium", "hard", "very_hard"):
        sub = [e for e in episodes if e["tier"] == tier]
        if sub:
            by_tier[tier] = {
                "n": len(sub),
                "succ": sum(int(e["success"]) for e in sub),
                "sr_pct": round(100.0 * sum(int(e["success"]) for e in sub) / len(sub), 2),
            }
    macro4 = round(float(np.mean([v["sr_pct"] for v in by_tier.values()])), 2) if by_tier else sr_pct
    wall_s = round(float(time.perf_counter() - t_arm0), 2)

    out = {
        "method": method,
        "n": n,
        "succ": succ,
        "sr_pct": sr_pct,
        "macro4_sr_pct": macro4,
        "by_tier": by_tier,
        "mean_steps": round(float(np.mean([e["steps"] for e in episodes])), 2),
        "mean_infer_calls": round(float(np.mean([e["infer_calls"] for e in episodes])), 2),
        "mean_infer_ms_per_ep": round(float(np.mean([e["infer_ms_total"] for e in episodes])), 1),
        "jam_ep_rate_pct": round(100.0 * sum(1 for e in episodes if e["jam_triggers"] > 0) / max(1, n), 2),
        "stall_ep_rate_pct": round(100.0 * sum(1 for e in episodes if e["stall_triggers"] > 0) / max(1, n), 2),
        "wall_s": wall_s,
        "episodes": episodes,
    }
    print(
        f"[ARM {engine.arch:4s}] {method:26s} | SR={succ:3d}/{n:3d} ({sr_pct:5.2f}%, Macro4={macro4:5.2f}%) | "
        f"jam={out['jam_ep_rate_pct']:4.1f}% stall={out['stall_ep_rate_pct']:4.1f}% | "
        f"ms/ep={out['mean_infer_ms_per_ep']:6.1f} | {wall_s:.1f}s",
        flush=True,
    )
    return out


def paired_compare(base_arm: Dict[str, Any], cand_arm: Dict[str, Any]) -> Dict[str, Any]:
    mb = {e["ep_key"]: bool(e["success"]) for e in base_arm["episodes"]}
    mc = {e["ep_key"]: bool(e["success"]) for e in cand_arm["episodes"]}
    keys = sorted(set(mb.keys()) & set(mc.keys()))
    n10 = sum(1 for k in keys if (not mb[k]) and mc[k])
    n01 = sum(1 for k in keys if mb[k] and (not mc[k]))
    n11 = sum(1 for k in keys if mb[k] and mc[k])
    n00 = sum(1 for k in keys if (not mb[k]) and (not mc[k]))
    n = max(1, len(keys))
    return {
        "n_pairs": len(keys),
        "delta_pp": round(100.0 * (n10 - n01) / n, 2),
        "cand_wins": n10,
        "base_wins": n01,
        "both_succ": n11,
        "both_fail": n00,
        "exact_mcnemar_p": round(exact_mcnemar_two_sided(n10, n01), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="BATCH-D Flow Singularities Pilot (3B+ Pi0.5 & Pi0 on MT50 FP32)")
    parser.add_argument("--unit_test", action="store_true", help="Run 0-GPU mathematical & Veto-3 unit tests only")
    parser.add_argument("--arch", type=str, default="pi05", choices=["pi05", "pi0"])
    parser.add_argument("--ckpt_dir", type=str, default="")
    parser.add_argument("--tokenizer_path", type=str, default=TOKENIZER_DEFAULT)
    parser.add_argument("--mw_config_json", type=str, default=MW_CFG_DEFAULT)
    parser.add_argument("--out_json", type=str, required=False, default="results/batchd_pilot.json")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--gate_a_trials", type=int, default=2)
    parser.add_argument("--full_trials", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--replan_steps", type=int, default=5)
    parser.add_argument("--include_highfreq_h1_in_full", action="store_true")
    args = parser.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    ckpt = args.ckpt_dir or (PI05_SFT_DEFAULT if args.arch == "pi05" else PI0_SFT_DEFAULT)
    mw_cfg = json.loads(pathlib.Path(args.mw_config_json).read_text(encoding="utf-8"))
    task_desc: Dict[str, str] = mw_cfg["TASK_DESCRIPTIONS"]
    all_50_tasks = sorted(task_desc.keys())
    task_to_tier: Dict[str, str] = {}
    for tier, tlist in mw_cfg["DIFFICULTY_TO_TASKS"].items():
        for t in tlist:
            task_to_tier[t] = tier

    out_path = pathlib.Path(args.out_json)
    t_start = time.perf_counter()
    engine = UnifiedMetaWorldFlowEngine(
        arch=args.arch,
        ckpt_dir=ckpt,
        tokenizer_path=args.tokenizer_path,
        action_horizon=args.replan_steps,
        num_steps=5,
        device="cuda",
    )
    preflight = run_step0_preflight(engine)

    # -------------------------------------------------------------------------
    # Phase 1: 15-Minute Gate A on Pre-Registered 16 Stratified Tasks (n = 32)
    # -------------------------------------------------------------------------
    gate_a_methods = [
        "vanilla_stochastic",
        "vanilla_zero_k5",
        "vanilla_zero_k2",
        "veto1_terminal_dir_clip",
        "veto1_isotropic_stall",
        "veto1_z_lift_retract",
        "veto1_highfreq_h1",
        "chain_d1_dissipative_qp",
        "chain_d2_bifurc_hyst",
        "chain_d1_d2_coupled",
    ]
    gate_a_arms: Dict[str, Any] = {}
    payload: Dict[str, Any] = {
        "experiment_id": f"BATCH-D-FLOW-SINGULARITIES-{args.arch.upper()}",
        "arch": args.arch,
        "ckpt_dir": ckpt,
        "robodojo_used": False,
        "benchmark": "MetaWorld-MT50",
        "seed": args.seed,
        "algebraic_invariants_audit": preflight,
        "gate_a_tasks": PRE_REGISTERED_GATE_A_16_TASKS,
        "gate_a_arms": gate_a_arms,
        "status": "RUNNING_GATE_A",
    }

    print(f"\n=== [Phase 1: Gate A ({len(PRE_REGISTERED_GATE_A_16_TASKS)} tasks x {args.gate_a_trials} = {16*args.gate_a_trials} CRN pairs)] ===", flush=True)
    for m in gate_a_methods:
        gate_a_arms[m] = eval_arm(
            engine=engine,
            method=m,
            task_list=PRE_REGISTERED_GATE_A_16_TASKS,
            task_descriptions=task_desc,
            task_to_tier=task_to_tier,
            trials_per_task=args.gate_a_trials,
            max_steps=args.max_steps,
            nominal_replan_steps=args.replan_steps,
            seed=args.seed,
        )
        atomic_write_json_utf8(out_path, payload)

    van_keys = ["vanilla_stochastic", "vanilla_zero_k5", "vanilla_zero_k2"]
    veto1_same_freq = ["veto1_terminal_dir_clip", "veto1_isotropic_stall", "veto1_z_lift_retract"]
    cand_keys = ["chain_d1_dissipative_qp", "chain_d2_bifurc_hyst", "chain_d1_d2_coupled"]

    best_van_k = max(van_keys, key=lambda k: gate_a_arms[k]["sr_pct"])
    best_veto1_k = max(veto1_same_freq, key=lambda k: gate_a_arms[k]["sr_pct"])
    best_cand_k = max(cand_keys, key=lambda k: gate_a_arms[k]["sr_pct"])

    delta_vs_best_van = round(gate_a_arms[best_cand_k]["sr_pct"] - gate_a_arms[best_van_k]["sr_pct"], 2)
    delta_vs_best_veto1 = round(gate_a_arms[best_cand_k]["sr_pct"] - gate_a_arms[best_veto1_k]["sr_pct"], 2)
    delta_vs_h1 = round(gate_a_arms[best_cand_k]["sr_pct"] - gate_a_arms["veto1_highfreq_h1"]["sr_pct"], 2)

    gate_a_summary = {
        "best_vanilla": {"method": best_van_k, "sr_pct": gate_a_arms[best_van_k]["sr_pct"]},
        "best_same_freq_veto1": {"method": best_veto1_k, "sr_pct": gate_a_arms[best_veto1_k]["sr_pct"]},
        "highfreq_h1_5x_compute": {"method": "veto1_highfreq_h1", "sr_pct": gate_a_arms["veto1_highfreq_h1"]["sr_pct"]},
        "best_candidate": {"method": best_cand_k, "sr_pct": gate_a_arms[best_cand_k]["sr_pct"]},
        "delta_vs_best_vanilla_pp": delta_vs_best_van,
        "delta_vs_best_same_freq_veto1_pp": delta_vs_best_veto1,
        "delta_vs_5x_highfreq_h1_pp": delta_vs_h1,
        "paired_vs_best_vanilla": paired_compare(gate_a_arms[best_van_k], gate_a_arms[best_cand_k]),
        "paired_vs_best_veto1": paired_compare(gate_a_arms[best_veto1_k], gate_a_arms[best_cand_k]),
        "paired_vs_highfreq_h1": paired_compare(gate_a_arms["veto1_highfreq_h1"], gate_a_arms[best_cand_k]),
    }
    payload["gate_a_summary"] = gate_a_summary

    # Hard Gate-A Dual Early-Stop Fuse:
    # Must beat strongest Vanilla (`max(stochastic, zero_k5, zero_k2)`) by >= +6.25 pp (at least +2 net wins on n=32)
    # AND strictly outperform strongest same-frequency Veto-1 trivial baseline (> 0.0 pp).
    if delta_vs_best_van < 6.25 or delta_vs_best_veto1 <= 0.0:
        payload["status"] = "EARLY_STOP_FALSIFIED_GATE_A"
        payload["total_wall_s"] = round(float(time.perf_counter() - t_start), 2)
        atomic_write_json_utf8(out_path, payload)
        print(
            f"\n[GATE-A EARLY STOP FUSE TRIGGERED] best_cand={best_cand_k} ({gate_a_arms[best_cand_k]['sr_pct']}%) vs "
            f"best_vanilla={best_van_k} ({gate_a_arms[best_van_k]['sr_pct']}%, delta={delta_vs_best_van:+.2f} pp) | "
            f"best_veto1={best_veto1_k} ({gate_a_arms[best_veto1_k]['sr_pct']}%, delta={delta_vs_best_veto1:+.2f} pp). "
            "Honest early stop — freeing GPU immediately!",
            flush=True,
        )
        return

    # -------------------------------------------------------------------------
    # Phase 2: Full MetaWorld-MT50 (All 50 Tasks x full_trials Paired CRN)
    # -------------------------------------------------------------------------
    print(f"\n=== [GATE A PASSED (+{delta_vs_best_van:.2f} pp)! Launching Full MT50 (50 tasks x {args.full_trials} = {50*args.full_trials} CRN pairs)] ===", flush=True)
    full_methods = [
        "vanilla_stochastic",
        "vanilla_zero_k5",
        "vanilla_zero_k2",
        "veto1_terminal_dir_clip",
        "veto1_isotropic_stall",
        "veto1_z_lift_retract",
        "chain_d1_dissipative_qp",
        "chain_d2_bifurc_hyst",
        "chain_d1_d2_coupled",
    ]
    if args.include_highfreq_h1_in_full:
        full_methods.insert(6, "veto1_highfreq_h1")

    full_arms: Dict[str, Any] = {}
    payload["status"] = "RUNNING_FULL_MT50"
    payload["full_mt50_arms"] = full_arms

    for m in full_methods:
        full_arms[m] = eval_arm(
            engine=engine,
            method=m,
            task_list=all_50_tasks,
            task_descriptions=task_desc,
            task_to_tier=task_to_tier,
            trials_per_task=args.full_trials,
            max_steps=args.max_steps,
            nominal_replan_steps=args.replan_steps,
            seed=args.seed,
        )
        atomic_write_json_utf8(out_path, payload)

    comparisons: Dict[str, Any] = {}
    for cand in cand_keys:
        comparisons[cand] = {
            base: paired_compare(full_arms[base], full_arms[cand])
            for base in full_methods
            if base != cand
        }

    payload["full_mt50_comparisons"] = comparisons
    payload["status"] = "COMPLETED_FULL_MT50"
    payload["total_wall_s"] = round(float(time.perf_counter() - t_start), 2)
    atomic_write_json_utf8(out_path, payload)
    print(f"\n[BATCH-D {args.arch.upper()} COMPLETE] Saved to {out_path} in {payload['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
