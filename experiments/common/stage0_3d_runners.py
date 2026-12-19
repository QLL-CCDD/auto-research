#!/usr/bin/env python3
"""Reusable 3D Strong-Baseline Gate-0 Probe Runners & Audited Steelman Primitives.

Eliminates ~35-45 KB of repetitive boilerplate per idea by providing:
  1. Physical initial-state SHA-256 fingerprinting & disjoint probe/holdout split verification (G5);
  2. Audited strict-FP32 steelman baselines for continuous dynamical action heads:
     - `DSALFirstOrderHead` (arXiv:2612.14443 closed-form 1st-order exponential ODE trajectory head)
     - `HermiteChunkInterpolator` (0-param cubic Hermite C1 action chunk Veto-1)
     - `CriticallyDamped2ndOrderFilter` (exact discrete zeta=1.0 zero-overshoot 2nd-order filter Veto-1)
  3. Audited strict-FP32 control & online sparse-RL primitives:
     - `PIDSteelman` (anti-windup + filtered derivative + 3x3 gain grid tuning so PID is never crippled)
     - `ppo_sum_kl_loss` (enforces `.sum(-1)` joint logprob/KL [G20], 1/|tau_i| episode weighting, `target_kl` brake)
     - `make_g33_subspace_projector` (unit-coordinate-RMS orthonormal basis Q*sqrt(D/k) [G33])
  4. `run_two_stage_gate0`:
     - Enforces `enforce_strict_fp32`, `assert_zero_t0_leakage`, and `assert_arm_parity` [G8/G12];
     - Runs Stage-0a (`Oracle/Nominal + >=2 steelmen`) -> `evaluate_gate0_probe`; auto-stops immediately on failure;
     - Runs Stage-0b (`Ours + 1 core ablation` on the same probe split) -> verifies dual net win (`>= +5pp` or `>= 2x`);
     - Atomically writes `results/stage0_probe.json`, returns `probe_receipt` aligned with the 3-request pipeline,
       and (when `receipt_path` + `request_key` are supplied) auto-delivers a key-bound `probe.json` on early stop.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:  # Local dispatcher PC may only have NumPy/SciPy while remote GPU nodes have PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import tier1_harness as th  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Physical Initial-State Fingerprinting & Disjoint Split Builder (G5)
# ---------------------------------------------------------------------------
def fingerprint_initial_state(state_obj: Any) -> str:
    """Compute canonical float32 SHA-256 fingerprint (24 hex chars) of a physical 3D initial state."""
    h = hashlib.sha256()
    if isinstance(state_obj, dict):
        if not state_obj:
            raise ValueError("empty initial state dict")
        for k in sorted(state_obj.keys()):
            h.update(str(k).encode("utf-8"))
            arr = np.ascontiguousarray(np.asarray(state_obj[k], dtype=np.float32)).reshape(-1)
            if arr.size == 0 or not np.isfinite(arr).all():
                raise ValueError(f"non-finite or empty initial state array at key={k}")
            arr_clean = np.where(np.abs(arr) == 0.0, np.float32(0.0), np.round(arr, 6))
            h.update(arr_clean.tobytes())
    else:
        if HAS_TORCH and isinstance(state_obj, torch.Tensor):
            state_obj = state_obj.detach().cpu().numpy()
        arr = np.ascontiguousarray(np.asarray(state_obj, dtype=np.float32)).reshape(-1)
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError("non-finite or empty initial state vector")
        arr_clean = np.where(np.abs(arr) == 0.0, np.float32(0.0), np.round(arr, 6))
        h.update(arr_clean.tobytes())
    return h.hexdigest()[:24]


def build_disjoint_probe_holdout_splits(
    probe_seeds: list[int],
    holdout_seeds: list[int],
    state_sampler_fn: Callable[[int], Any],
) -> dict[str, Any]:
    """Sample physical initial states for probe & holdout seeds and verify strict disjointness."""
    if not probe_seeds or not holdout_seeds:
        raise ValueError("probe_seeds and holdout_seeds must both be non-empty")
    if set(probe_seeds) & set(holdout_seeds):
        raise ValueError(f"G5 seed overlap between probe and holdout: {set(probe_seeds) & set(holdout_seeds)}")
    p_ids = [fingerprint_initial_state(state_sampler_fn(int(s))) for s in probe_seeds]
    h_ids = [fingerprint_initial_state(state_sampler_fn(int(s))) for s in holdout_seeds]
    all_ids = p_ids + h_ids
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("G5 physical initial state collision detected across or within probe/holdout seeds")
    return {
        "probe_seeds": [int(s) for s in probe_seeds],
        "tier1_holdout_seeds": [int(s) for s in holdout_seeds],
        "probe_state_ids": p_ids,
        "holdout_state_ids": h_ids,
    }


# ---------------------------------------------------------------------------
# 2. Continuous Dynamical Action Head Steelmen (DSAL 2612.14443 + Hermite / 2nd-Order Filter)
# ---------------------------------------------------------------------------
_BaseModule = nn.Module if HAS_TORCH else object


class DSALFirstOrderHead(_BaseModule):  # type: ignore[misc]
    """Closed-form 1st-order continuous exponential ODE action chunk head (arXiv:2612.14443 steelman)."""

    def __init__(self, obs_dim: int, act_dim: int, chunk_len: int = 8, hidden_dim: int = 256):
        if not HAS_TORCH:
            raise RuntimeError("DSALFirstOrderHead requires PyTorch on the target GPU node")
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.chunk_len = int(chunk_len)
        self.backbone = nn.Sequential(
            nn.Linear(self.obs_dim, hidden_dim, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, dtype=torch.float32),
            nn.SiLU(),
        )
        self.a_inf_proj = nn.Linear(hidden_dim, self.act_dim, dtype=torch.float32)
        self.log_rate_proj = nn.Linear(hidden_dim, self.act_dim, dtype=torch.float32)
        tau = torch.linspace(1.0 / self.chunk_len, 1.0, self.chunk_len, dtype=torch.float32)
        self.register_buffer("tau_grid", tau.view(1, self.chunk_len, 1))

    def forward(self, obs: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        if obs.dtype != torch.float32 or a_prev.dtype != torch.float32:
            raise TypeError("G12 violation: DSALFirstOrderHead requires strict torch.float32 inputs")
        feat = self.backbone(obs)
        a_inf = torch.tanh(self.a_inf_proj(feat)).unsqueeze(1)
        lam = torch.nn.functional.softplus(self.log_rate_proj(feat)).clamp(0.1, 25.0).unsqueeze(1)
        a0 = a_prev.unsqueeze(1)
        decay = torch.exp(-lam * self.tau_grid)
        return a_inf + (a0 - a_inf) * decay


class HermiteChunkInterpolator:
    """Zero-parameter C1 cubic Hermite action-chunk interpolator (mandatory 1-step Veto-1)."""

    def __init__(self, chunk_len: int = 8, action_limit: float = 1.0):
        self.chunk_len = int(chunk_len)
        self.action_limit = float(action_limit)
        s = np.linspace(1.0 / self.chunk_len, 1.0, self.chunk_len, dtype=np.float32)[:, None]
        self.h00 = 2.0 * s**3 - 3.0 * s**2 + 1.0
        self.h10 = s**3 - 2.0 * s**2 + s
        self.h01 = -2.0 * s**3 + 3.0 * s**2
        self.h11 = s**3 - s**2

    def interpolate(
        self,
        a_start: np.ndarray,
        v_start: np.ndarray,
        a_end: np.ndarray,
        v_end: np.ndarray | None = None,
    ) -> np.ndarray:
        a0 = np.asarray(a_start, dtype=np.float32)
        v0 = np.asarray(v_start, dtype=np.float32)
        a1 = np.asarray(a_end, dtype=np.float32)
        v1 = np.zeros_like(a1) if v_end is None else np.asarray(v_end, dtype=np.float32)
        chunk = self.h00 * a0[None, :] + self.h10 * v0[None, :] + self.h01 * a1[None, :] + self.h11 * v1[None, :]
        return np.clip(chunk, -self.action_limit, self.action_limit).astype(np.float32)


class CriticallyDamped2ndOrderFilter:
    """Exact discrete zero-overshoot critically-damped (zeta=1.0) 2nd-order filter (mandatory Veto-1)."""

    def __init__(self, act_dim: int, omega_n: float = 18.0, dt: float = 0.05, action_limit: float = 1.0):
        self.act_dim = int(act_dim)
        self.omega_n = float(omega_n)
        self.dt = float(dt)
        self.action_limit = float(action_limit)
        self.pos = np.zeros(self.act_dim, dtype=np.float32)
        self.vel = np.zeros(self.act_dim, dtype=np.float32)

    def reset(self, init_action: np.ndarray | None = None) -> None:
        self.pos = (
            np.zeros(self.act_dim, dtype=np.float32)
            if init_action is None
            else np.asarray(init_action, dtype=np.float32).copy()
        )
        self.vel = np.zeros(self.act_dim, dtype=np.float32)

    def step(self, target_action: np.ndarray) -> np.ndarray:
        u = np.asarray(target_action, dtype=np.float32)
        w, dt = self.omega_n, self.dt
        exp_w = float(np.exp(-w * dt))
        err = self.pos - u
        new_pos = u + (err + (self.vel + w * err) * dt) * exp_w
        new_vel = (self.vel - w * (self.vel + w * err) * dt) * exp_w
        self.pos = np.clip(new_pos, -self.action_limit, self.action_limit).astype(np.float32)
        self.vel = new_vel.astype(np.float32)
        return self.pos.copy()


# ---------------------------------------------------------------------------
# 3. Control & Online Sparse-RL Steelman Primitives (PID Grid + G20/G33 Safe PPO)
# ---------------------------------------------------------------------------
class PIDSteelman:
    """Anti-windup filtered-derivative PID controller with automated probe-split gain grid search."""

    def __init__(
        self,
        dim: int,
        kp: float = 2.0,
        kd: float = 0.25,
        ki: float = 0.0,
        dt: float = 0.05,
        action_limit: float = 1.0,
        deriv_alpha: float = 0.35,
    ):
        self.dim = int(dim)
        self.kp, self.kd, self.ki = float(kp), float(kd), float(ki)
        self.dt = float(dt)
        self.action_limit = float(action_limit)
        self.deriv_alpha = float(deriv_alpha)
        self.integral = np.zeros(self.dim, dtype=np.float32)
        self.prev_err: np.ndarray | None = None
        self.filt_d = np.zeros(self.dim, dtype=np.float32)

    def reset(self) -> None:
        self.integral.fill(0.0)
        self.prev_err = None
        self.filt_d.fill(0.0)

    def act(self, error_vec: np.ndarray) -> np.ndarray:
        err = np.asarray(error_vec, dtype=np.float32)
        raw_d = np.zeros_like(err) if self.prev_err is None else (err - self.prev_err) / max(self.dt, 1e-6)
        self.prev_err = err.copy()
        self.filt_d = (self.deriv_alpha * raw_d + (1.0 - self.deriv_alpha) * self.filt_d).astype(np.float32)
        self.integral = np.clip(self.integral + err * self.dt, -0.5, 0.5).astype(np.float32)
        u = self.kp * err + self.kd * self.filt_d + self.ki * self.integral
        return np.clip(u, -self.action_limit, self.action_limit).astype(np.float32)

    @classmethod
    def tune_grid(
        cls,
        dim: int,
        eval_controller_fn: Callable[["PIDSteelman"], float],
        kp_grid: tuple[float, ...] = (1.0, 2.5, 5.0),
        kd_grid: tuple[float, ...] = (0.05, 0.25, 0.60),
        dt: float = 0.05,
        action_limit: float = 1.0,
    ) -> tuple["PIDSteelman", float]:
        best_sr = -1.0
        best_ctrl = cls(dim=dim, kp=kp_grid[0], kd=kd_grid[0], dt=dt, action_limit=action_limit)
        for kp in kp_grid:
            for kd in kd_grid:
                cand = cls(dim=dim, kp=kp, kd=kd, dt=dt, action_limit=action_limit)
                sr = float(eval_controller_fn(cand))
                if sr > best_sr:
                    best_sr = sr
                    best_ctrl = cand
        return best_ctrl, best_sr


def ppo_sum_kl_loss(
    logp_new_per_dim: Any,
    logp_old_per_dim: Any,
    advantages: Any,
    episode_lengths: Any,
    clip_eps: float = 0.2,
    target_kl: float = 0.02,
) -> dict[str, Any]:
    """G20 & PLAYBOOK §13.2 compliant PPO objective:
    - Enforces `.sum(dim=-1)` over action/chunk dimensions (NEVER `.mean()`);
    - Weights samples by `w_i = 1 / |tau_i|` normalized to mean 1;
    - Computes exact `approx_kl` and `kl_brake_triggered` flag.
    Supports both PyTorch tensors (on GPU nodes) and NumPy float32 arrays (for local 0-GPU verification).
    """
    if HAS_TORCH and isinstance(logp_new_per_dim, torch.Tensor):
        if logp_new_per_dim.ndim < 2 or logp_new_per_dim.shape != logp_old_per_dim.shape:
            raise ValueError("expected (B, action_dims...) tensors for joint `.sum()` logprob")
        flat_new = logp_new_per_dim.reshape(logp_new_per_dim.shape[0], -1)
        flat_old = logp_old_per_dim.reshape(logp_old_per_dim.shape[0], -1)
        joint_new = flat_new.sum(dim=-1)
        joint_old = flat_old.sum(dim=-1)
        log_ratio = joint_new - joint_old
        ratio = torch.exp(log_ratio)
        approx_kl = ((ratio - 1.0) - log_ratio).mean()
        inv_len = 1.0 / torch.clamp(episode_lengths.to(torch.float32), min=1.0)
        weights = inv_len / inv_len.mean().clamp(min=1e-8)
        adv = advantages.to(torch.float32)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        policy_loss = -(torch.minimum(surr1, surr2) * weights).mean()
        kl_val = float(approx_kl.detach().cpu().item())
        return {
            "loss": policy_loss,
            "approx_kl": kl_val,
            "kl_brake_triggered": bool(kl_val > target_kl),
            "kl_reduction_mode": "sum",
        }

    arr_new = np.asarray(logp_new_per_dim, dtype=np.float32)
    arr_old = np.asarray(logp_old_per_dim, dtype=np.float32)
    if arr_new.ndim < 2 or arr_new.shape != arr_old.shape:
        raise ValueError("expected (B, action_dims...) arrays for joint `.sum()` logprob")
    j_new = arr_new.reshape(arr_new.shape[0], -1).sum(axis=-1)
    j_old = arr_old.reshape(arr_old.shape[0], -1).sum(axis=-1)
    log_r = j_new - j_old
    rat = np.exp(log_r)
    kl_f = float(np.mean((rat - 1.0) - log_r))
    inv_l = 1.0 / np.maximum(np.asarray(episode_lengths, dtype=np.float32), 1.0)
    w = inv_l / max(float(np.mean(inv_l)), 1e-8)
    adv_np = np.asarray(advantages, dtype=np.float32)
    loss_f = float(-np.mean(np.minimum(rat * adv_np, np.clip(rat, 1.0 - clip_eps, 1.0 + clip_eps) * adv_np) * w))
    return {
        "loss": loss_f,
        "approx_kl": kl_f,
        "kl_brake_triggered": bool(kl_f > target_kl),
        "kl_reduction_mode": "sum",
    }


def make_g33_subspace_projector(full_dim: int, subspace_dim: int, seed: int = 42) -> Any:
    """Create strict-FP32 G33 unit-coordinate-RMS basis `B` of shape `(D, k)` where `mean(B^2)*k/D == 1`."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((int(full_dim), int(subspace_dim)))
    basis = th.unit_rms_orthonormal_basis(raw).astype(np.float32)
    return torch.from_numpy(basis) if HAS_TORCH else basis


# ---------------------------------------------------------------------------
# 4. Two-Stage Gate-0 Orchestrator (Auto-Stops at Stage-0a if No Headroom)
# ---------------------------------------------------------------------------
def run_two_stage_gate0(
    *,
    idea_id: str,
    exp_dir: str | Path,
    benchmark_name: str,
    arm_configs: dict[str, dict[str, Any]],
    obs_t0_by_regime: dict[str, Any],
    probe_seeds: list[int],
    holdout_seeds: list[int],
    probe_state_ids: list[str],
    holdout_state_ids: list[str],
    stage0a_eval_fn: Callable[[list[int]], dict[str, Any]],
    stage0b_duel_fn: Callable[[list[int]], dict[str, Any]],
    min_solvable_sr: float = 0.60,
    min_headroom_sr: float = 0.15,
    min_duel_gain: float = 0.05,
    min_alt_ratio: float = 2.0,
    fp32_seed: int = 42,
    receipt_path: str | Path | None = None,
    request_key: str | None = None,
) -> dict[str, Any]:
    """Run Stage-0a -> Gate-0 check -> (only if passed) Stage-0b single-seed duel -> emit key-safe probe artifacts.

    In the 3-request pipeline (`scope` -> `probe` -> `confirm`), a failed Gate-0 probe stops immediately and
    delivers `{"key": request_key, "probe": probe_receipt}` to `receipt_path` without opening Tier-1. When the
    probe passes, callers run Tier-1 and deliver `{"key": request_key, "probe": payload["probe_receipt"], "pilot": ...}`.
    """
    if (receipt_path is None) != (request_key is None):
        raise ValueError("receipt_path and request_key must be provided together")
    if request_key is not None and not str(request_key).strip():
        raise ValueError("request_key must be non-empty when receipt_path is given")

    fp_info = th.enforce_strict_fp32(seed=fp32_seed)
    t0_info = th.assert_zero_t0_leakage(obs_t0_by_regime, atol=1e-6)
    parity_info = th.assert_arm_parity(arm_configs)

    edir = Path(exp_dir)
    res_dir = edir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    try:
        rel_exp = edir.resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        rel_exp = edir.as_posix()
    probe_rel = f"{rel_exp}/results/stage0_probe.json"

    s0a = stage0a_eval_fn(list(probe_seeds))
    oracle_sr = float(s0a["oracle_sr"])
    baseline_srs = {str(k): float(v) for k, v in s0a["baseline_srs"].items()}
    alt_ratio = s0a.get("alt_metric_ratio")

    g0_inputs = {
        "oracle_or_nominal_sr": oracle_sr,
        "baseline_srs": baseline_srs,
        "probe_seeds": [int(x) for x in probe_seeds],
        "tier1_holdout_seeds": [int(x) for x in holdout_seeds],
        "probe_state_ids": list(probe_state_ids),
        "holdout_state_ids": list(holdout_state_ids),
    }
    if alt_ratio is not None:
        g0_inputs["alt_metric_ratio"] = float(alt_ratio)

    g0_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs=baseline_srs,
        probe_seeds=g0_inputs["probe_seeds"],
        tier1_holdout_seeds=g0_inputs["tier1_holdout_seeds"],
        min_solvable_sr=min_solvable_sr,
        min_headroom_sr=min_headroom_sr,
        alt_metric_ratio=float(alt_ratio) if alt_ratio is not None else None,
        min_alt_ratio=min_alt_ratio,
        probe_state_ids=g0_inputs["probe_state_ids"],
        holdout_state_ids=g0_inputs["holdout_state_ids"],
    )

    if not g0_receipt["gate0_passed"]:
        probe_rec = {
            "inputs": g0_inputs,
            "arm_configs": arm_configs,
            "duel_passed": False,
            "source": probe_rel,
        }
        payload = {
            "idea_id": idea_id,
            "benchmark": benchmark_name,
            "stage_stopped": "Stage-0a",
            "fp32": fp_info,
            "t0_leakage": t0_info,
            "arm_parity": parity_info,
            "gate0": g0_receipt,
            "inputs": g0_inputs,
            "duel_passed": False,
            "source": probe_rel,
            "probe_receipt": probe_rec,
        }
        th.atomic_write_json_no_bom(res_dir / "stage0_probe.json", payload)
        if receipt_path is not None and request_key is not None:
            th.atomic_write_json_no_bom(Path(receipt_path), {"key": str(request_key), "probe": probe_rec})
        return payload

    # Stage-0a passed -> proceed to Stage-0b (Ours + 1 Core Ablation on same probe_seeds)
    s0b = stage0b_duel_fn(list(probe_seeds))
    ours_sr = float(s0b["ours_sr"])
    abl_sr = float(s0b["ablation_sr"])
    duel_alt_spec = s0b.get("duel_alt") if isinstance(s0b.get("duel_alt"), dict) else None
    duel_alt = s0b.get("duel_alt_ratio")
    if duel_alt_spec is not None:
        # Recompute ratio from raw worst-case duel margin (P0-04)
        direction = str(duel_alt_spec.get("direction", "")).lower()
        o_val = float(duel_alt_spec["ours"])
        a_val = float(duel_alt_spec["ablation"])
        b_map = duel_alt_spec.get("baselines") or {}
        if set(b_map.keys()) != set(baseline_srs.keys()) or not b_map:
            raise ValueError("duel_alt.baselines keys must exactly match baseline_srs")
        b_vals = [float(v) for v in b_map.values()]
        if direction == "higher":
            best_b = max(b_vals)
            if best_b <= 0 or a_val <= 0:
                raise ValueError("higher-is-better duel_alt requires positive baseline/ablation values")
            computed_ratio = min(o_val / best_b, o_val / a_val)
        elif direction == "lower":
            best_b = min(b_vals)
            if o_val <= 0:
                raise ValueError("lower-is-better duel_alt requires positive ours value")
            computed_ratio = min(best_b / o_val, a_val / o_val)
        else:
            raise ValueError(f"duel_alt.direction must be 'higher' or 'lower', got {direction!r}")
        duel_alt = float(computed_ratio)
    best_base = max(baseline_srs.values())
    sr_win = (ours_sr - best_base >= min_duel_gain - 1e-9) and (ours_sr - abl_sr >= min_duel_gain - 1e-9)
    ratio_win = (duel_alt is not None) and (float(duel_alt) >= min_alt_ratio)
    duel_ok = bool(sr_win or ratio_win)

    probe_rec = {
        "inputs": g0_inputs,
        "ours_sr": ours_sr,
        "ablation_sr": abl_sr,
        "arm_configs": arm_configs,
        "duel_passed": duel_ok,
        "source": probe_rel,
    }
    if duel_alt_spec is not None:
        probe_rec["duel_alt"] = {
            "metric": str(duel_alt_spec.get("metric", "")),
            "direction": str(duel_alt_spec["direction"]).lower(),
            "ours": float(duel_alt_spec["ours"]),
            "ablation": float(duel_alt_spec["ablation"]),
            "baselines": {str(k): float(v) for k, v in duel_alt_spec["baselines"].items()},
        }
    if duel_alt is not None:
        probe_rec["duel_alt_ratio"] = float(duel_alt)

    payload = {
        "idea_id": idea_id,
        "benchmark": benchmark_name,
        "stage_stopped": "Stage-0b_PASS" if duel_ok else "Stage-0b_FAIL",
        "fp32": fp_info,
        "t0_leakage": t0_info,
        "arm_parity": parity_info,
        "gate0": g0_receipt,
        "inputs": g0_inputs,
        "ours_sr": ours_sr,
        "ablation_sr": abl_sr,
        "duel_alt_ratio": duel_alt,
        "net_vs_best_steelman_pp": round((ours_sr - best_base) * 100.0, 2),
        "net_vs_ablation_pp": round((ours_sr - abl_sr) * 100.0, 2),
        "duel_passed": duel_ok,
        "source": probe_rel,
        "probe_receipt": probe_rec,
    }
    th.atomic_write_json_no_bom(res_dir / "stage0_probe.json", payload)
    if not duel_ok and receipt_path is not None and request_key is not None:
        th.atomic_write_json_no_bom(Path(receipt_path), {"key": str(request_key), "probe": probe_rec})
    return payload


def _self_test() -> int:
    import json
    import tempfile

    th.enforce_strict_fp32(seed=7)
    splits = build_disjoint_probe_holdout_splits(
        [1, 2], [101, 102, 103],
        state_sampler_fn=lambda s: {"qpos": np.array([s * 0.1, -0.5, 0.25], dtype=np.float32)},
    )
    assert len(splits["probe_state_ids"]) == 2 and len(splits["holdout_state_ids"]) == 3

    if HAS_TORCH:
        head = DSALFirstOrderHead(obs_dim=12, act_dim=4, chunk_len=6)
        out = head(torch.zeros(2, 12, dtype=torch.float32), torch.ones(2, 4, dtype=torch.float32) * 0.2)
        assert out.shape == (2, 6, 4) and out.dtype == torch.float32

    herm = HermiteChunkInterpolator(chunk_len=6)
    ch = herm.interpolate(np.zeros(4), np.zeros(4), np.ones(4) * 0.5)
    assert ch.shape == (6, 4) and np.allclose(ch[-1], 0.5, atol=1e-5)

    filt = CriticallyDamped2ndOrderFilter(act_dim=4, omega_n=20.0, dt=0.05)
    filt.reset(np.zeros(4))
    for _ in range(40):
        pos = filt.step(np.ones(4) * 0.6)
    assert np.all(pos <= 0.6 + 1e-6) and np.all(pos > 0.58)

    pid, best_sr = PIDSteelman.tune_grid(dim=3, eval_controller_fn=lambda c: 0.7 if c.kp == 2.5 else 0.4)
    assert pid.kp == 2.5 and best_sr == 0.7

    ppo_res = ppo_sum_kl_loss(
        np.zeros((8, 6, 4), dtype=np.float32),
        np.zeros((8, 6, 4), dtype=np.float32),
        np.ones(8, dtype=np.float32),
        np.array([10, 20, 40, 80, 10, 20, 40, 80], dtype=np.float32),
    )
    assert ppo_res["kl_reduction_mode"] == "sum" and abs(ppo_res["approx_kl"]) < 1e-7
    proj = make_g33_subspace_projector(32, 4)
    assert tuple(proj.shape) == (32, 4)

    arms_cfg = {
        "ours": {"action_dim": 4, "obs_dim": 12, "max_steps": 150, "action_limit": 1.0, "control_hz": 20},
        "dsal": {"action_dim": 4, "obs_dim": 12, "max_steps": 150, "action_limit": 1.0, "control_hz": 20},
        "hermite": {"action_dim": 4, "obs_dim": 12, "max_steps": 150, "action_limit": 1.0, "control_hz": 20},
    }
    obs_t0 = {"nom": np.zeros((2, 12), dtype=np.float32), "pert": np.zeros((2, 12), dtype=np.float32)}

    with tempfile.TemporaryDirectory() as td:
        called_0b = []
        stop_rec = Path(td) / "state/T-STOP/v1/probe.json"
        # 1) Stage-0a fail must NOT call stage0b_duel_fn and writes key-bound early-stop probe receipt
        r_stop = run_two_stage_gate0(
            idea_id="T-STOP", exp_dir=Path(td) / "stop_case", benchmark_name="Mock3D",
            arm_configs=arms_cfg, obs_t0_by_regime=obs_t0,
            probe_seeds=splits["probe_seeds"], holdout_seeds=splits["tier1_holdout_seeds"],
            probe_state_ids=splits["probe_state_ids"], holdout_state_ids=splits["holdout_state_ids"],
            stage0a_eval_fn=lambda _: {"oracle_sr": 0.80, "baseline_srs": {"dsal": 0.72, "hermite": 0.70}},
            stage0b_duel_fn=lambda _: called_0b.append(1) or {"ours_sr": 0.9, "ablation_sr": 0.5},
            receipt_path=stop_rec, request_key="T-STOP@mock:probe",
        )
        assert r_stop["stage_stopped"] == "Stage-0a" and not called_0b
        assert not (Path(td) / "stop_case/batch_receipts").exists()
        saved_stop = json.loads(stop_rec.read_text(encoding="utf-8"))
        assert saved_stop["key"] == "T-STOP@mock:probe" and saved_stop["probe"]["duel_passed"] is False

        # 2) Stage-0a + Stage-0b pass returns probe_receipt without writing partial probe-only receipt
        pass_rec = Path(td) / "state/T-PASS/v1/probe.json"
        r_pass = run_two_stage_gate0(
            idea_id="T-PASS", exp_dir=Path(td) / "pass_case", benchmark_name="Mock3D",
            arm_configs=arms_cfg, obs_t0_by_regime=obs_t0,
            probe_seeds=splits["probe_seeds"], holdout_seeds=splits["tier1_holdout_seeds"],
            probe_state_ids=splits["probe_state_ids"], holdout_state_ids=splits["holdout_state_ids"],
            stage0a_eval_fn=lambda _: {"oracle_sr": 0.85, "baseline_srs": {"dsal": 0.54, "hermite": 0.50}},
            stage0b_duel_fn=lambda _: {"ours_sr": 0.64, "ablation_sr": 0.55},
            receipt_path=pass_rec, request_key="T-PASS@mock:probe",
        )
        assert r_pass["duel_passed"] and r_pass["probe_receipt"]["duel_passed"] is True
        assert not pass_rec.exists()  # caller appends Tier-1 `pilot` before writing full `probe.json`

    print("STAGE0_3D_RUNNERS_SELFTEST_OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Reusable 3D Gate-0 Probe Runners & Steelman Primitives")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
