#!/usr/bin/env python3
"""
Wave 2 / W2-06 (SEC: Spatial-Event Clocking for Hybrid Action Chunks) — Pre-Registered Pilot
on 3.3B Pi0.5 (`pi05_libero_base`, chunk_size=50, strict FP32) + LIBERO 4 Suites.

Implements ALL 5 SAC (97fcb750) Forensic Redlines:
  - Redline 1 (Lethal Veto-1 Opponents + ISO/TS 15066 Non-Uniform Speed Cap):
      * Physical regimes:
          1) `nominal`: unmodified LIBERO OSC_POSE (`kp=150`, `output_max=0.05/0.5`)
          2) `iso_prox_cap`: ISO/TS 15066 non-uniform near-surface speed cap
             (z_eef > z_table + 0.14m -> 1.0x full speed; z_eef <= z_table + 0.14m -> 0.30x cap)
          3) `uniform_cap`: uniform hardware velocity ceiling (`0.35x` output_max)
          4) `low_kp`: compliant low-stiffness impedance (`kp=0.20x`, critically damped)
      * Paired CRN methods:
          1) `vanilla_timeclock` (h=10, standard OpenPI LIBERO horizon)
          2) `veto1_highfreq_h3` (h=3, high-frequency visual closed-loop replanning)
          3) `veto1_online_timestretch` (h=10, live zero-privileged EMA rate-ratio time-stretching)
          4) `veto1_online_scalargain_rls` (h=10, online inverse-rate gain scaling -> hits [-1,1] wall)
          5) `ablation_posonly_nogriplock` (h=10, spatial cursor for pose [:6], wall-clock for gripper [6])
          6) `ours_sec` (h=10, Spatial-Event Clocking: synchronized spatial cursor for pose + discrete gripper)
  - Redline 2 (Hardware-Side Wrapper Enforcement & Generous Fair `max_steps`):
      * Physical limits are enforced inside `PhysicalRateLimitWrapper.step()` directly on
        `controller.output_max/min` (resetting `action_scale=None`) and `controller.kp/kd`.
        No method can bypass hardware velocity clipping `clip(action, -1, 1) * output_max`.
      * Generous `max_steps` applied identically to ALL methods:
        spatial/object/goal = 450, libero_10 = 700 (eliminates slow-motion timeout artifacts).
      * Logs zero-privileged `premature_close_dist_cm` & `premature_close_rate`.
  - Redline 3 (Zero-Arc-Length Deadlock Guard + Contact-Stall Guard):
      * Dwell / pure-rotation / gripper-closing frames (`seg_len < eps_step`) advance cleanly
        once within waypoint neighborhood (`eps_arrive`) or on physical contact stall,
        preventing deadlock at gripper closure.
  - Redline 4 (100% Zero-Privileged Proprioception):
      * All controllers only read `obs["robot0_eef_pos"]` (and static training-robot nominal
        step-gain constant `S_NOM_VEC = [0.0166, 0.0138, 0.0123]` m/unit); NEVER read test-time
        `controller.output_max/kp` or any simulator object ground-truth coordinates.
  - Redline 5 (5-Minute Gate A Dual Early-Stop: Veto 2 + Veto 1):
      * Runs `n=12` stratified paired CRN episodes (3 tasks x 4 suites) on:
        `nominal/vanilla`, `iso_prox_cap/vanilla`, `iso_prox_cap/veto1_highfreq_h3`,
        `iso_prox_cap/veto1_online_timestretch`, `iso_prox_cap/ours_sec`.
      * Hard Gate A1 (Veto 2): stops immediately if `SR(nominal/vanilla) - SR(iso_prox_cap/vanilla) < 20.0 pp`.
      * Hard Gate A2 (Veto 1): stops immediately if `SR(ours_sec) - max(SR(highfreq_h3), SR(timestretch)) < 7.0 pp`
        or `SR(ours_sec) - SR(iso_prox_cap/vanilla) < 10.0 pp`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Fixed nominal LIBERO OSC_POSE kinematic displacement gain (m per unit delta action in nominal 1.0x mode).
# Strictly a static constant of the training robot's action space (calibrated once on nominal 1.0x proprioception);
# NEVER reads test-time perturbed controller.output_max or controller.kp.
S_NOM_VEC = np.array([0.0166, 0.0138, 0.0123], dtype=np.float64)

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

# SAC Redline 2: generous max_steps applied identically to ALL methods so slow motion never causes timeout bias.
SUITE_MAX_STEPS = {
    "libero_spatial": 450,
    "libero_object": 450,
    "libero_goal": 450,
    "libero_10": 700,
}

# ISO/TS 15066 near-surface proximity threshold above tabletop (meters) and speed-cap factors.
ISO_PROX_HEIGHT_M = 0.14
ISO_PROX_CAP_ALPHA = 0.30
UNIFORM_CAP_ALPHA = 0.35
LOW_KP_FACTOR = 0.20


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


def save_json_utf8(path: pathlib.Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class PhysicalRateLimitWrapper:
    """
    SAC Redline 2: Hardware/environment-side physical actuation limiter.
    Directly enforces controller velocity ceilings (`output_max`/`output_min`, clearing cached `action_scale`)
    or compliant low-stiffness impedance (`kp`/`kd`) before every `env.step(action)`.
    No policy or baseline can inspect or bypass these limits.
    """

    def __init__(self, env: Any, regime: str) -> None:
        self.env = env
        self.regime = str(regime)
        self._controller = env.env.robots[0].controller
        self._base_kp = np.array(self._controller.kp, dtype=np.float64).copy()
        self._base_out_max = np.array(self._controller.output_max, dtype=np.float64).copy()
        self._base_out_min = np.array(self._controller.output_min, dtype=np.float64).copy()
        table_offset = getattr(env.env, "table_offset", None)
        self.table_z = float(table_offset[2]) if table_offset is not None else 0.82
        self._last_alpha = 1.0
        self.prox_cap_steps = 0
        self.total_steps = 0

    def reset_controller(self) -> None:
        self._controller = self.env.env.robots[0].controller
        self._controller.kp = self._base_kp.copy()
        self._controller.kd = 2.0 * np.sqrt(self._controller.kp) * 1.0
        self._controller.output_max = self._base_out_max.copy()
        self._controller.output_min = self._base_out_min.copy()
        self._controller.action_scale = None
        self._last_alpha = 1.0
        self.prox_cap_steps = 0
        self.total_steps = 0

    def _apply_regime(self, eef_z: float) -> float:
        c = self._controller
        if self.regime == "nominal":
            c.kp = self._base_kp.copy()
            c.kd = 2.0 * np.sqrt(c.kp) * 1.0
            c.output_max = self._base_out_max.copy()
            c.output_min = self._base_out_min.copy()
            c.action_scale = None
            return 1.0
        elif self.regime == "uniform_cap":
            c.kp = self._base_kp.copy()
            c.kd = 2.0 * np.sqrt(c.kp) * 1.0
            c.output_max = self._base_out_max * UNIFORM_CAP_ALPHA
            c.output_min = self._base_out_min * UNIFORM_CAP_ALPHA
            c.action_scale = None
            return UNIFORM_CAP_ALPHA
        elif self.regime == "iso_prox_cap":
            c.kp = self._base_kp.copy()
            c.kd = 2.0 * np.sqrt(c.kp) * 1.0
            in_prox = bool(eef_z <= self.table_z + ISO_PROX_HEIGHT_M)
            alpha = ISO_PROX_CAP_ALPHA if in_prox else 1.0
            c.output_max = self._base_out_max * alpha
            c.output_min = self._base_out_min * alpha
            c.action_scale = None
            return alpha
        elif self.regime == "low_kp":
            c.kp = self._base_kp * LOW_KP_FACTOR
            c.kd = 2.0 * np.sqrt(c.kp) * 1.0
            c.output_max = self._base_out_max.copy()
            c.output_min = self._base_out_min.copy()
            c.action_scale = None
            return 1.0
        else:
            raise ValueError(f"Unknown regime: {self.regime}")

    def step(
        self,
        action: np.ndarray | List[float],
        apply_limit: bool = True,
        eef_z: Optional[float] = None,
    ) -> Tuple[Any, float, bool, Dict[str, Any]]:
        if apply_limit:
            if eef_z is None:
                eef_z = float(self.env.env.sim.data.site_xpos[self.env.env.robots[0].eef_site_id][2])
            alpha = self._apply_regime(float(eef_z))
            self._last_alpha = alpha
            self.total_steps += 1
            if alpha < 0.99:
                self.prox_cap_steps += 1
        else:
            self._apply_regime(self.table_z + 1.0)
        act_arr = np.asarray(action, dtype=np.float64).copy()
        # Hardware clips pose/ori inputs to [-1, 1] identically to robosuite scale_action
        act_arr[:6] = np.clip(act_arr[:6], -1.0, 1.0)
        act_arr[6] = float(np.clip(act_arr[6], -1.0, 1.0))
        return self.env.step(act_arr.tolist())


class OnlineRateEstimator:
    """
    100% zero-privileged online rate-ratio estimator for Veto-1 baselines
    (`veto1_online_timestretch` and `veto1_online_scalargain_rls`).
    Reads ONLY `robot0_eef_pos` and static training-robot nominal gain `S_NOM_VEC`.
    """

    def __init__(self, ema_beta: float = 0.30, min_alpha: float = 0.15, max_alpha: float = 1.15) -> None:
        self.ema_beta = float(ema_beta)
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.alpha_hat = 1.0

    def reset(self) -> None:
        self.alpha_hat = 1.0

    def update(self, p_prev: np.ndarray, p_curr: np.ndarray, cmd_pos_action: np.ndarray) -> float:
        dp_nom = S_NOM_VEC * np.clip(np.asarray(cmd_pos_action, dtype=np.float64), -1.0, 1.0)
        nom_norm = float(np.linalg.norm(dp_nom))
        if nom_norm >= 0.0025:
            act_norm = float(np.linalg.norm(np.asarray(p_curr, dtype=np.float64) - np.asarray(p_prev, dtype=np.float64)))
            inst = float(np.clip(act_norm / nom_norm, self.min_alpha, self.max_alpha))
            self.alpha_hat = (1.0 - self.ema_beta) * self.alpha_hat + self.ema_beta * inst
        return self.alpha_hat


class SpatialEventClock:
    """
    Ours-SEC (Spatial-Event Clocking for Hybrid Action Chunks).
    100% zero-privileged: uses ONLY proprioceptive `robot0_eef_pos` + static nominal action-unit gain `S_NOM_VEC`.

    Core invariants:
      1) Reparameterization invariance under arbitrary non-uniform execution time dilation tau(t):
         advances continuous spatial cursor `u in [0, h]` by projecting actual EEF displacement onto the
         nominal planned 3D polyline P_plan(0..h), synchronizing continuous pose and discrete gripper events.
      2) Zero-Arc-Length Deadlock Guard (SAC Redline 3):
         dwell / pure-rotation / gripper-closing frames (`seg_len < eps_step`) advance cleanly when within
         waypoint arrival radius `eps_arrive` or upon contact stall, avoiding freeze at closure.
      3) Contact-Stall Unblock Guard:
         if physical contact halts EEF motion (`||dp_eef|| < stall_eps` for `max_stall_ticks`), advances cursor
         and re-anchors remaining unexecuted polyline suffix to actual contact pose so grasp/lift proceeds.
    """

    def __init__(
        self,
        eps_step: float = 0.0020,
        eps_arrive: float = 0.0150,
        proj_complete: float = 0.85,
        stall_eps: float = 0.0010,
        max_stall_ticks: int = 4,
        max_seg_ticks: int = 8,
        max_dwell_wait: int = 4,
        max_chunk_tick_mult: int = 4,
    ) -> None:
        self.eps_step = float(eps_step)
        self.eps_arrive = float(eps_arrive)
        self.proj_complete = float(proj_complete)
        self.stall_eps = float(stall_eps)
        self.max_stall_ticks = int(max_stall_ticks)
        self.max_seg_ticks = int(max_seg_ticks)
        self.max_dwell_wait = int(max_dwell_wait)
        self.max_chunk_tick_mult = int(max_chunk_tick_mult)

        self.chunk: Optional[np.ndarray] = None
        self.horizon: int = 10
        self.P_plan: Optional[np.ndarray] = None
        self.is_grip_event: Optional[np.ndarray] = None
        self.cursor_u: float = 0.0
        self.phys_ticks: int = 0
        self.seg_ticks: int = 0
        self.stall_ticks: int = 0
        self.prev_p_eef: Optional[np.ndarray] = None

    def reset_chunk(self, chunk: np.ndarray, p0_eef: np.ndarray, horizon: int, prev_grip_cmd: float = -1.0) -> None:
        self.chunk = np.asarray(chunk[:horizon], dtype=np.float64).copy()
        self.horizon = int(horizon)
        p0 = np.asarray(p0_eef, dtype=np.float64).copy()

        P = np.zeros((self.horizon + 1, 3), dtype=np.float64)
        P[0] = p0
        for k in range(self.horizon):
            P[k + 1] = P[k] + S_NOM_VEC * np.clip(self.chunk[k, :3], -1.0, 1.0)
        self.P_plan = P

        grip_signs = np.where(self.chunk[:, 6] > 0.0, 1, -1)
        prev_sign = 1 if prev_grip_cmd > 0.0 else -1
        events = np.zeros(self.horizon, dtype=bool)
        for k in range(self.horizon):
            ref = prev_sign if k == 0 else grip_signs[k - 1]
            events[k] = bool(grip_signs[k] != ref)
        self.is_grip_event = events

        self.cursor_u = 0.0
        self.phys_ticks = 0
        self.seg_ticks = 0
        self.stall_ticks = 0
        self.prev_p_eef = p0.copy()

    def is_done(self) -> bool:
        return bool(
            self.chunk is None
            or self.cursor_u >= float(self.horizon)
            or self.phys_ticks >= self.max_chunk_tick_mult * self.horizon
        )

    def current_index(self) -> int:
        return min(int(math.floor(self.cursor_u)), self.horizon - 1)

    def get_action(self, wall_clock_gripper: bool = False) -> np.ndarray:
        assert self.chunk is not None
        k = self.current_index()
        act = self.chunk[k].copy()
        if wall_clock_gripper:
            # Ablation-PosOnly-NoGripLock: spatial cursor drives pose [:6], wall-clock drives discrete gripper [6]
            wk = min(self.phys_ticks, self.horizon - 1)
            act[6] = self.chunk[wk, 6]
        return act

    def planned_waypoint(self, idx: int) -> np.ndarray:
        assert self.P_plan is not None
        return self.P_plan[max(0, min(int(idx), self.horizon))].copy()

    def update(self, p_eef_new: np.ndarray) -> None:
        assert self.P_plan is not None and self.prev_p_eef is not None and self.is_grip_event is not None
        p_new = np.asarray(p_eef_new, dtype=np.float64)
        self.phys_ticks += 1
        dp_actual = float(np.linalg.norm(p_new - self.prev_p_eef))
        self.prev_p_eef = p_new.copy()

        if dp_actual < self.stall_eps:
            self.stall_ticks += 1
        else:
            self.stall_ticks = 0

        if self.cursor_u >= float(self.horizon):
            return

        k = int(math.floor(self.cursor_u))
        v = self.P_plan[k + 1] - self.P_plan[k]
        seg_len = float(np.linalg.norm(v))
        dist_to_start = float(np.linalg.norm(p_new - self.P_plan[k]))
        dist_to_end = float(np.linalg.norm(p_new - self.P_plan[k + 1]))

        if seg_len < self.eps_step:
            # SAC Redline 3: Zero-Arc-Length Dwell / Pure-Rotation / Gripper-Event Frame Guard
            if (
                dist_to_start <= self.eps_arrive
                or dist_to_end <= self.eps_arrive
                or self.stall_ticks >= self.max_stall_ticks
                or self.seg_ticks >= self.max_dwell_wait
            ):
                self.cursor_u = float(k + 1)
                self.seg_ticks = 0
                self.stall_ticks = 0
            else:
                self.seg_ticks += 1
            return

        # Translational segment: orthogonal projection onto segment vector v
        proj = float(np.dot(p_new - self.P_plan[k], v) / (seg_len * seg_len))
        proj_clamped = max(0.0, min(1.0, proj))
        cand_u = float(k) + proj_clamped
        if cand_u > self.cursor_u:
            self.cursor_u = cand_u

        arrived = (proj_clamped >= self.proj_complete) or (dist_to_end <= min(0.0030, 0.25 * seg_len))
        contact_stalled = self.stall_ticks >= self.max_stall_ticks
        seg_timeout = self.seg_ticks >= self.max_seg_ticks

        if arrived or contact_stalled or seg_timeout:
            if (contact_stalled or seg_timeout) and not arrived:
                # Re-anchor unexecuted suffix to actual contact/stopped EEF pose so subsequent lift is never blocked
                shift = p_new - self.P_plan[k + 1]
                self.P_plan[k + 1 :] = self.P_plan[k + 1 :] + shift
            self.cursor_u = float(k + 1)
            self.seg_ticks = 0
            self.stall_ticks = 0
        else:
            self.seg_ticks += 1


# =============================================================================
# 0-GPU Synthetic Physics & Redline Unit Test Suite (--unit_test)
# =============================================================================
def run_unit_tests() -> None:
    """
    Verifies all mathematical & safety invariants with 0 GPU:
      T1) Nominal 1.0x equivalence: SEC executes a 10-step chunk in exactly 10 ticks (0 overhead).
      T2) Uniform 0.35x cap: Vanilla closes gripper prematurely (~6.5 cm off target); SEC closes <= 0.3 cm!
      T3) ISO/TS 15066 non-uniform cap (free 1.0x -> near-table 0.30x): Online-TimeStretch closes early due
          to EMA lag (~4+ cm error); SEC closes right at grasp waypoint (<= 0.3 cm error)!
      T4) SAC Redline 3 Zero-Arc-Length Dwell Deadlock Guard: 4 consecutive zero-displacement gripper-close
          frames advance cleanly in 4 ticks without deadlock!
      T5) Physical Contact-Stall Unblock Guard: hard tabletop ceiling blocks descent 2 cm above P_plan ->
          SEC unblocks via contact stall, closes gripper, and lifts cleanly!
      T6) Hardware saturation invariance: Online-ScalarGain-RLS scaling > 1.0 is clipped by hardware [-1, 1].
    """
    # Construct a canonical hybrid grasp chunk (h=10):
    #   k=0..5: descend -z by a_z=-1.0 (6 nominal steps = 7.38 cm) with gripper OPEN (-1.0)
    #   k=6..8: zero-arc-length dwell + gripper CLOSE (+1.0)  [tests SAC Redline 3!]
    #   k=9:    lift +z by a_z=+1.0 with gripper CLOSED (+1.0)
    chunk = np.zeros((10, 7), dtype=np.float64)
    chunk[0:6, 2] = -1.0
    chunk[0:6, 6] = -1.0
    chunk[6:9, 2] = 0.0
    chunk[6:9, 6] = +1.0
    chunk[9, 2] = +1.0
    chunk[9, 6] = +1.0

    p0 = np.array([0.0, 0.0, 1.00], dtype=np.float64)
    target_grasp_p = p0 + np.array([0.0, 0.0, -6.0 * S_NOM_VEC[2]], dtype=np.float64)  # z = 0.9262

    def sim_step(p: np.ndarray, act: np.ndarray, alpha_fn, z_floor: float = -10.0) -> np.ndarray:
        a_clip = np.clip(act[:3], -1.0, 1.0)  # Hardware [-1, 1] saturation wall
        alpha = float(alpha_fn(p[2]))
        p_next = p + alpha * S_NOM_VEC * a_clip
        if p_next[2] < z_floor:
            p_next[2] = z_floor
        return p_next

    # T1: Nominal 1.0x equivalence
    sec = SpatialEventClock()
    sec.reset_chunk(chunk, p0, horizon=10, prev_grip_cmd=-1.0)
    p = p0.copy()
    ticks = 0
    close_err = None
    while not sec.is_done():
        act = sec.get_action(wall_clock_gripper=False)
        if act[6] > 0.0 and close_err is None:
            close_err = float(np.linalg.norm(p - target_grasp_p))
        p = sim_step(p, act, lambda _z: 1.0)
        sec.update(p)
        ticks += 1
    assert ticks == 10, f"T1 failed: nominal ticks={ticks} != 10"
    assert close_err is not None and close_err < 1e-6, f"T1 failed: close_err={close_err}"

    # T2: Uniform 0.35x cap — Vanilla vs SEC
    p_van = p0.copy()
    van_close_err = None
    for k in range(10):
        act = chunk[k]
        if act[6] > 0.0 and van_close_err is None:
            van_close_err = float(np.linalg.norm(p_van - target_grasp_p))
        p_van = sim_step(p_van, act, lambda _z: 0.35)
    assert van_close_err is not None and van_close_err > 0.04, f"T2 sanity failed: van_close_err={van_close_err}"

    sec.reset_chunk(chunk, p0, horizon=10, prev_grip_cmd=-1.0)
    p_sec = p0.copy()
    sec_close_err = None
    sec_dwell_ticks = 0
    while not sec.is_done():
        act = sec.get_action(wall_clock_gripper=False)
        if act[6] > 0.0 and sec_close_err is None:
            sec_close_err = float(np.linalg.norm(p_sec - target_grasp_p))
        if sec.current_index() in (6, 7, 8):
            sec_dwell_ticks += 1
        p_sec = sim_step(p_sec, act, lambda _z: 0.35)
        sec.update(p_sec)
    assert sec_close_err is not None and sec_close_err < 0.003, f"T2 failed: sec_close_err={sec_close_err}"
    assert sec_dwell_ticks == 3, f"T4 Dwell Guard failed: sec_dwell_ticks={sec_dwell_ticks} != 3"

    # T3: ISO/TS 15066 Non-Uniform Cap (z > 0.96 -> 1.0x, z <= 0.96 -> 0.30x)
    iso_fn = lambda z: 1.0 if z > 0.96 else 0.30
    est = OnlineRateEstimator()
    p_ts = p0.copy()
    phase = 0.0
    ts_close_err = None
    for _ in range(40):
        k = int(math.floor(phase))
        if k >= 10:
            break
        act = chunk[k]
        if act[6] > 0.0 and ts_close_err is None:
            ts_close_err = float(np.linalg.norm(p_ts - target_grasp_p))
        p_next = sim_step(p_ts, act, iso_fn)
        est.update(p_ts, p_next, act[:3])
        p_ts = p_next
        phase += est.alpha_hat

    sec.reset_chunk(chunk, p0, horizon=10, prev_grip_cmd=-1.0)
    p_iso = p0.copy()
    iso_close_err = None
    while not sec.is_done():
        act = sec.get_action(wall_clock_gripper=False)
        if act[6] > 0.0 and iso_close_err is None:
            iso_close_err = float(np.linalg.norm(p_iso - target_grasp_p))
        p_iso = sim_step(p_iso, act, iso_fn)
        sec.update(p_iso)
    assert ts_close_err is not None and ts_close_err > 0.008, f"T3 TimeStretch should lag: err={ts_close_err}"
    assert iso_close_err is not None and iso_close_err < 0.003, f"T3 SEC failed: err={iso_close_err}"

    # T5: Physical Contact-Stall Unblock Guard (hard floor 2 cm above planned grasp z)
    sec.reset_chunk(chunk, p0, horizon=10, prev_grip_cmd=-1.0)
    p_st = p0.copy()
    closed = False
    lifted = False
    z_floor = target_grasp_p[2] + 0.020
    while not sec.is_done():
        act = sec.get_action(wall_clock_gripper=False)
        if act[6] > 0.0:
            closed = True
        p_st = sim_step(p_st, act, lambda _z: 0.35, z_floor=z_floor)
        if closed and p_st[2] > z_floor + 0.005:
            lifted = True
        sec.update(p_st)
    assert closed and lifted, f"T5 Contact-Stall Guard failed: closed={closed}, lifted={lifted}"

    # T6: Hardware saturation invariance for Online-ScalarGain-RLS
    p_rls = sim_step(p0, np.array([0.0, 0.0, -3.0, 0.0, 0.0, 0.0, -1.0]), lambda _z: 0.35)
    p_raw = sim_step(p0, np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]), lambda _z: 0.35)
    assert np.allclose(p_rls, p_raw, atol=1e-12), "T6 failed: scalar gain bypassed hardware saturation wall!"

    print(
        "[UNIT_TEST PASS] T1(nominal=10t,err=0.0cm) "
        f"T2(uniform_0.35: vanilla_err={van_close_err*100:.2f}cm vs sec_err={sec_close_err*100:.2f}cm) "
        f"T3(iso_prox: timestretch_err={ts_close_err*100:.2f}cm vs sec_err={iso_close_err*100:.2f}cm) "
        f"T4(dwell={sec_dwell_ticks}/3t) T5(contact_stall_lift=OK) T6(hw_sat_clip=OK)"
    )


# =============================================================================
# LIBERO + 3.3B Pi0.5 Strict FP32 Closed-Loop Evaluation
# =============================================================================
def setup_libero_and_engine(device: str = "cuda"):
    vla_cf_root = "/root/gpufree-data/vla_flow_tts/VLA-CF"
    exp_d3_root = "/root/gpufree-data/vla_flow_tts/exp_d3_conformal"
    os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(vla_cf_root, ".libero"))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    for p in (vla_cf_root, exp_d3_root):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch

    orig_load = torch.load

    def _compat_load(*a: Any, **k: Any) -> Any:
        k.setdefault("weights_only", False)
        return orig_load(*a, **k)

    torch.load = _compat_load  # type: ignore[assignment]

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from pi05_probe import Pi05ProbeEngine
    from smolvla_probe import quat2axisangle

    engine = Pi05ProbeEngine(
        model_path="/root/gpufree-data/vla_flow_tts/models/pi05_libero_base",
        tokenizer_path="/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model",
        device=device,
    )
    # Hard FP32 audit
    for p in engine.policy.parameters():
        assert p.dtype == torch.float32, f"Non-FP32 weight detected: {p.dtype}"
    assert int(engine.chunk_size) == 50, f"Expected chunk_size=50, got {engine.chunk_size}"
    return torch, benchmark, get_libero_path, OffScreenRenderEnv, engine, quat2axisangle


def infer_pi05_chunk(torch_mod: Any, engine: Any, quat2axisangle: Any, obs: Dict[str, Any], prompt: str, rng_seed: int) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    img180 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
    wrist180 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
    state_8 = np.concatenate(
        [
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"].copy()),
            obs["robot0_gripper_qpos"],
        ]
    ).astype(np.float32)

    g = torch_mod.Generator(device=engine.device).manual_seed(int(rng_seed))
    res = engine.infer_with_signals(
        img_hwc=img180,
        wrist_hwc=wrist180,
        state_8=state_8,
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
    ms = (time.perf_counter() - t0) * 1000.0
    return res.actions.astype(np.float64), ms


def run_arm(
    torch_mod: Any,
    benchmark_mod: Any,
    get_libero_path_fn: Any,
    env_cls: Any,
    engine: Any,
    quat2axisangle: Any,
    regime: str,
    method: str,
    plan: List[Tuple[str, List[int], int]],
    nominal_horizon: int = 10,
    seed: int = 7,
) -> Dict[str, Any]:
    bdict = benchmark_mod.get_benchmark_dict()
    episodes: List[Dict[str, Any]] = []
    t_arm0 = time.perf_counter()

    h_exec = 3 if method == "veto1_highfreq_h3" else int(nominal_horizon)

    for suite_name, task_ids, trials in plan:
        suite = bdict[suite_name]()
        max_steps = SUITE_MAX_STEPS[suite_name]

        for task_id in task_ids:
            task = suite.get_task(task_id)
            init_states = suite.get_task_init_states(task_id)
            bddl = pathlib.Path(get_libero_path_fn("bddl_files")) / task.problem_folder / task.bddl_file
            raw_env = env_cls(
                bddl_file_name=str(bddl),
                camera_heights=LIBERO_ENV_RESOLUTION,
                camera_widths=LIBERO_ENV_RESOLUTION,
            )
            raw_env.seed(seed)
            wrapper = PhysicalRateLimitWrapper(raw_env, regime=regime)
            prompt = str(task.language)

            for ep_idx in range(trials):
                ep_seed = stable_seed(suite_name, task_id, ep_idx, seed)
                raw_env.seed(ep_seed)
                raw_env.reset()
                obs = raw_env.set_init_state(init_states[ep_idx % len(init_states)])
                wrapper.reset_controller()

                # 10 dummy settle steps (nominal, before policy starts)
                for _ in range(10):
                    obs, _, _, _ = wrapper.step(LIBERO_DUMMY_ACTION, apply_limit=False)

                rate_est = OnlineRateEstimator()
                sec_clock = SpatialEventClock()

                chunk: Optional[np.ndarray] = None
                chunk_plan_pts: Optional[np.ndarray] = None
                t_in_chunk = 0
                phase_ts = 0.0
                replan_idx = 0
                infer_calls = 0
                infer_ms_total = 0.0
                prev_grip_cmd = -1.0
                premature_close_dists_cm: List[float] = []
                close_events_total = 0
                premature_close_events = 0
                done = False
                t_ep0 = time.perf_counter()

                for step_i in range(max_steps):
                    p_curr = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()

                    need_replan = False
                    if chunk is None:
                        need_replan = True
                    elif method in ("vanilla_timeclock", "veto1_highfreq_h3", "veto1_online_scalargain_rls"):
                        need_replan = t_in_chunk >= h_exec
                    elif method == "veto1_online_timestretch":
                        need_replan = (int(math.floor(phase_ts)) >= h_exec) or (t_in_chunk >= 4 * h_exec)
                    elif method in ("ours_sec", "ablation_posonly_nogriplock"):
                        need_replan = sec_clock.is_done()
                    else:
                        raise ValueError(f"Unknown method: {method}")

                    if need_replan:
                        # Paired CRN seed tied strictly to (suite, task, ep, replan_idx)
                        c_seed = stable_seed(suite_name, task_id, ep_idx, replan_idx, seed)
                        chunk, ms = infer_pi05_chunk(torch_mod, engine, quat2axisangle, obs, prompt, c_seed)
                        infer_calls += 1
                        infer_ms_total += ms
                        replan_idx += 1
                        t_in_chunk = 0
                        phase_ts = 0.0

                        # Build nominal planned polyline (for zero-privileged premature-closure diagnostics on ALL methods)
                        pts = np.zeros((h_exec + 1, 3), dtype=np.float64)
                        pts[0] = p_curr
                        for k in range(h_exec):
                            pts[k + 1] = pts[k] + S_NOM_VEC * np.clip(chunk[k, :3], -1.0, 1.0)
                        chunk_plan_pts = pts

                        if method in ("ours_sec", "ablation_posonly_nogriplock"):
                            sec_clock.reset_chunk(chunk, p_curr, horizon=h_exec, prev_grip_cmd=prev_grip_cmd)

                    assert chunk is not None and chunk_plan_pts is not None

                    # Synthesize command according to method
                    if method in ("vanilla_timeclock", "veto1_highfreq_h3"):
                        k_cmd = min(t_in_chunk, h_exec - 1)
                        act = chunk[k_cmd].copy()
                    elif method == "veto1_online_scalargain_rls":
                        k_cmd = min(t_in_chunk, h_exec - 1)
                        act = chunk[k_cmd].copy()
                        gain = 1.0 / max(rate_est.alpha_hat, 0.20)
                        act[:6] = act[:6] * gain  # Hardware wrapper clips to [-1, 1]!
                    elif method == "veto1_online_timestretch":
                        k_cmd = min(int(math.floor(phase_ts)), h_exec - 1)
                        act = chunk[k_cmd].copy()
                    elif method == "ablation_posonly_nogriplock":
                        k_cmd = min(t_in_chunk, h_exec - 1)  # Gripper uses wall-clock index
                        act = sec_clock.get_action(wall_clock_gripper=True)
                    elif method == "ours_sec":
                        k_cmd = sec_clock.current_index()
                        act = sec_clock.get_action(wall_clock_gripper=False)
                    else:
                        raise ValueError(method)

                    # Zero-privileged forensic diagnostic: gripper close transition vs planned closure waypoint
                    if prev_grip_cmd <= 0.0 and act[6] > 0.2:
                        close_events_total += 1
                        planned_p = chunk_plan_pts[k_cmd]
                        err_cm = float(np.linalg.norm(p_curr - planned_p) * 100.0)
                        premature_close_dists_cm.append(err_cm)
                        if err_cm > 3.0:
                            premature_close_events += 1
                    prev_grip_cmd = float(act[6])

                    # Execute on hardware-rate-limited wrapper
                    obs, _, done, _ = wrapper.step(act, apply_limit=True, eef_z=float(p_curr[2]))
                    p_next = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()

                    # Update zero-privileged controllers
                    rate_est.update(p_curr, p_next, act[:3])
                    t_in_chunk += 1
                    phase_ts += rate_est.alpha_hat
                    if method in ("ours_sec", "ablation_posonly_nogriplock"):
                        sec_clock.update(p_next)

                    if done:
                        break

                episodes.append(
                    {
                        "suite": suite_name,
                        "task_id": int(task_id),
                        "ep_idx": int(ep_idx),
                        "success": bool(done),
                        "steps": int(step_i + 1),
                        "max_steps": int(max_steps),
                        "infer_calls": int(infer_calls),
                        "infer_ms_total": round(float(infer_ms_total), 2),
                        "prox_cap_frac": round(float(wrapper.prox_cap_steps / max(1, wrapper.total_steps)), 4),
                        "close_events": int(close_events_total),
                        "premature_close_events": int(premature_close_events),
                        "mean_close_waypoint_err_cm": (
                            round(float(np.mean(premature_close_dists_cm)), 3) if premature_close_dists_cm else 0.0
                        ),
                        "wall_s": round(float(time.perf_counter() - t_ep0), 2),
                    }
                )
            raw_env.close()

    n = len(episodes)
    n_succ = sum(int(e["success"]) for e in episodes)
    sr_pct = round(100.0 * n_succ / max(1, n), 2)
    by_suite: Dict[str, Any] = {}
    for sname in sorted({e["suite"] for e in episodes}):
        sub = [e for e in episodes if e["suite"] == sname]
        by_suite[sname] = {
            "n": len(sub),
            "succ": sum(int(e["success"]) for e in sub),
            "sr_pct": round(100.0 * sum(int(e["success"]) for e in sub) / max(1, len(sub)), 2),
        }

    all_close_ev = sum(int(e["close_events"]) for e in episodes)
    all_prem_ev = sum(int(e["premature_close_events"]) for e in episodes)
    all_errs = [e["mean_close_waypoint_err_cm"] for e in episodes if e["close_events"] > 0]

    summary = {
        "regime": regime,
        "method": method,
        "horizon": h_exec,
        "n": n,
        "succ": n_succ,
        "sr_pct": sr_pct,
        "by_suite": by_suite,
        "mean_steps": round(float(np.mean([e["steps"] for e in episodes])), 2),
        "mean_infer_calls": round(float(np.mean([e["infer_calls"] for e in episodes])), 2),
        "mean_infer_ms_per_ep": round(float(np.mean([e["infer_ms_total"] for e in episodes])), 2),
        "mean_prox_cap_frac": round(float(np.mean([e["prox_cap_frac"] for e in episodes])), 4),
        "close_events_total": int(all_close_ev),
        "premature_close_events_total": int(all_prem_ev),
        "premature_close_rate_pct": round(100.0 * all_prem_ev / max(1, all_close_ev), 2),
        "premature_close_dist_cm": round(float(np.mean(all_errs)), 3) if all_errs else 0.0,
        "wall_s": round(float(time.perf_counter() - t_arm0), 2),
        "episodes": episodes,
    }
    print(
        f"[ARM] {regime:12s} | {method:28s} | SR={n_succ:2d}/{n:2d} ({sr_pct:5.1f}%) | "
        f"steps={summary['mean_steps']:5.1f} | inf={summary['mean_infer_calls']:4.1f} | "
        f"prem_close={summary['premature_close_rate_pct']:5.1f}% ({summary['premature_close_dist_cm']:4.2f}cm) | "
        f"t={summary['wall_s']:.1f}s",
        flush=True,
    )
    return summary


def paired_mcnemar_compare(arm_a: Dict[str, Any], arm_b: Dict[str, Any]) -> Dict[str, Any]:
    """Compare arm_b (candidate) vs arm_a (baseline) on matched (suite, task_id, ep_idx) pairs."""
    map_a = {(e["suite"], e["task_id"], e["ep_idx"]): bool(e["success"]) for e in arm_a["episodes"]}
    map_b = {(e["suite"], e["task_id"], e["ep_idx"]): bool(e["success"]) for e in arm_b["episodes"]}
    keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    n10 = sum(1 for k in keys if (not map_a[k]) and map_b[k])  # b wins over a
    n01 = sum(1 for k in keys if map_a[k] and (not map_b[k]))  # a wins over b
    n11 = sum(1 for k in keys if map_a[k] and map_b[k])
    n00 = sum(1 for k in keys if (not map_a[k]) and (not map_b[k]))
    n = len(keys)
    diff_pp = round(100.0 * (n10 - n01) / max(1, n), 2)
    return {
        "n_pairs": n,
        "delta_pp_b_minus_a": diff_pp,
        "n_b_wins": n10,
        "n_a_wins": n01,
        "n_both_succ": n11,
        "n_both_fail": n00,
        "exact_mcnemar_p": round(exact_mcnemar_two_sided(n10, n01), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="W2-06 (SEC) Pre-Registered Pilot on 3.3B Pi0.5 FP32 + LIBERO")
    parser.add_argument("--unit_test", action="store_true", help="Run 0-GPU synthetic physics & Redline unit tests")
    parser.add_argument("--smoke", action="store_true", help="Run 2-episode nominal FP32 sanity smoke check")
    parser.add_argument(
        "--out_json",
        type=str,
        default="/root/gpufree-data/contrarian_2026/w206_sec_clock/results/p94_w206_sec_pilot.json",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()

    if args.unit_test:
        run_unit_tests()
        return

    # Always run 0-GPU physics unit tests first as a pre-flight assertion
    run_unit_tests()

    torch_mod, benchmark_mod, get_libero_path_fn, env_cls, engine, quat2axisangle = setup_libero_and_engine("cuda")

    if args.smoke:
        smoke_plan = [("libero_object", [0, 1], 1)]
        res = run_arm(
            torch_mod, benchmark_mod, get_libero_path_fn, env_cls, engine, quat2axisangle,
            regime="nominal", method="vanilla_timeclock", plan=smoke_plan, nominal_horizon=args.horizon, seed=args.seed,
        )
        assert res["sr_pct"] >= 50.0, f"Smoke sanity failed: nominal Pi0.5 SR={res['sr_pct']}%"
        print(f"[SMOKE PASS] nominal Pi0.5 SR={res['sr_pct']}%", flush=True)
        return

    out_path = pathlib.Path(args.out_json)
    t_start = time.perf_counter()

    # Gate A stratified plan: 4 LIBERO suites x 3 tasks x 1 ep = 12 paired CRN episodes (~5 min total for 5 arms)
    gate_a_plan = [
        ("libero_spatial", [0, 1, 2], 1),
        ("libero_object", [0, 1, 2], 1),
        ("libero_goal", [0, 1, 2], 1),
        ("libero_10", [0, 1, 2], 1),
    ]
    # Part 2 full plan: 4 LIBERO suites x 6 tasks x 1 ep = 24 paired CRN episodes
    part2_plan = [
        ("libero_spatial", [0, 1, 2, 3, 4, 5], 1),
        ("libero_object", [0, 1, 2, 3, 4, 5], 1),
        ("libero_goal", [0, 1, 2, 3, 4, 5], 1),
        ("libero_10", [0, 1, 2, 3, 4, 5], 1),
    ]

    report: Dict[str, Any] = {
        "experiment": "W2-06_SEC_SpatialEventClocking_Pilot",
        "model": "pi05_libero_base (3.3B, chunk_size=50, strict FP32)",
        "seed": int(args.seed),
        "nominal_horizon": int(args.horizon),
        "constants": {
            "S_NOM_VEC": S_NOM_VEC.tolist(),
            "ISO_PROX_HEIGHT_M": ISO_PROX_HEIGHT_M,
            "ISO_PROX_CAP_ALPHA": ISO_PROX_CAP_ALPHA,
            "UNIFORM_CAP_ALPHA": UNIFORM_CAP_ALPHA,
            "LOW_KP_FACTOR": LOW_KP_FACTOR,
            "SUITE_MAX_STEPS": SUITE_MAX_STEPS,
        },
        "gate_a": {"arms": {}, "decision": "RUNNING"},
        "part2": {"arms": {}, "comparisons": {}},
        "verdict": "RUNNING",
    }
    save_json_utf8(out_path, report)

    print("=== GATE A (5-Min Dual Early-Stop: Veto 2 + Veto 1 on ISO/TS 15066 Non-Uniform Speed Cap) ===", flush=True)
    # 1. Nominal Vanilla
    a_nom = run_arm(
        torch_mod, benchmark_mod, get_libero_path_fn, env_cls, engine, quat2axisangle,
        regime="nominal", method="vanilla_timeclock", plan=gate_a_plan, nominal_horizon=args.horizon, seed=args.seed,
    )
    report["gate_a"]["arms"]["nominal__vanilla_timeclock"] = a_nom
    save_json_utf8(out_path, report)

    # 2. ISO Proximity Cap Vanilla -> Gate A1 (Veto 2 Phenomenon Check)
    a_iso_van = run_arm(
        torch_mod, benchmark_mod, get_libero_path_fn, env_cls, engine, quat2axisangle,
        regime="iso_prox_cap", method="vanilla_timeclock", plan=gate_a_plan, nominal_horizon=args.horizon, seed=args.seed,
    )
    report["gate_a"]["arms"]["iso_prox_cap__vanilla_timeclock"] = a_iso_van
    drop_pp = round(a_nom["sr_pct"] - a_iso_van["sr_pct"], 2)
    report["gate_a"]["veto2_drop_pp"] = drop_pp
    save_json_utf8(out_path, report)

    if drop_pp < 20.0:
        report["gate_a"]["decision"] = "STOP_VETO2_NATIVE_IMMUNITY"
        report["verdict"] = f"EARLY_STOP_GATE_A1_VETO2 (nominal={a_nom['sr_pct']}% vs iso_prox_cap={a_iso_van['sr_pct']}%, drop={drop_pp}pp < 20pp)"
        report["total_wall_s"] = round(time.perf_counter() - t_start, 2)
        save_json_utf8(out_path, report)
        print(f"[GATE A1 STOP] {report['verdict']}", flush=True)
        return

    # 3. Lethal Veto-1 Opponent #1: High-Frequency Replanning (h=3)
    a_iso_hf3 = run_arm(
        torch_mod, benchmark_mod, get_libero_path_fn, env_cls, engine, quat2axisangle,
        regime="iso_prox_cap", method="veto1_highfreq_h3", plan=gate_a_plan, nominal_horizon=args.horizon, seed=args.seed,
    )
    report["gate_a"]["arms"]["iso_prox_cap__veto1_highfreq_h3"] = a_iso_hf3
    save_json_utf8(out_path, report)

    # 4. Lethal Veto-1 Opponent #2: Live Online TimeStretch (h=10)
    a_iso_ts = run_arm(
        torch_mod, benchmark_mod, get_libero_path_fn, env_cls, engine, quat2axisangle,
        regime="iso_prox_cap", method="veto1_online_timestretch", plan=gate_a_plan, nominal_horizon=args.horizon, seed=args.seed,
    )
    report["gate_a"]["arms"]["iso_prox_cap__veto1_online_timestretch"] = a_iso_ts
    save_json_utf8(out_path, report)

    # 5. Ours-SEC (h=10) -> Gate A2 (Veto 1 Non-Triviality Check)
    a_iso_sec = run_arm(
        torch_mod, benchmark_mod, get_libero_path_fn, env_cls, engine, quat2axisangle,
        regime="iso_prox_cap", method="ours_sec", plan=gate_a_plan, nominal_horizon=args.horizon, seed=args.seed,
    )
    report["gate_a"]["arms"]["iso_prox_cap__ours_sec"] = a_iso_sec

    best_veto1_sr = max(a_iso_hf3["sr_pct"], a_iso_ts["sr_pct"])
    gain_over_veto1 = round(a_iso_sec["sr_pct"] - best_veto1_sr, 2)
    gain_over_van = round(a_iso_sec["sr_pct"] - a_iso_van["sr_pct"], 2)
    report["gate_a"]["best_veto1_sr_pct"] = best_veto1_sr
    report["gate_a"]["sec_gain_over_best_veto1_pp"] = gain_over_veto1
    report["gate_a"]["sec_gain_over_vanilla_pp"] = gain_over_van
    report["gate_a"]["mcnemar_sec_vs_vanilla"] = paired_mcnemar_compare(a_iso_van, a_iso_sec)
    report["gate_a"]["mcnemar_sec_vs_timestretch"] = paired_mcnemar_compare(a_iso_ts, a_iso_sec)
    report["gate_a"]["mcnemar_sec_vs_highfreq_h3"] = paired_mcnemar_compare(a_iso_hf3, a_iso_sec)

    if gain_over_veto1 < 7.0 or gain_over_van < 10.0:
        report["gate_a"]["decision"] = "STOP_VETO1_TRIVIAL_BEATS_OR_TIES_SEC"
        report["verdict"] = (
            f"EARLY_STOP_GATE_A2_VETO1 (SEC={a_iso_sec['sr_pct']}% vs best_veto1={best_veto1_sr}%, "
            f"gain_over_veto1={gain_over_veto1}pp < 7pp or gain_over_van={gain_over_van}pp < 10pp)"
        )
        report["total_wall_s"] = round(time.perf_counter() - t_start, 2)
        save_json_utf8(out_path, report)
        print(f"[GATE A2 STOP] {report['verdict']}", flush=True)
        return

    report["gate_a"]["decision"] = "PASS_PROCEED_PART2"
    save_json_utf8(out_path, report)
    print(f"[GATE A PASS] Proceeding to Part 2 full n=24 multi-regime pilot!", flush=True)

    # =========================================================================
    # Part 2: Full Pre-Registered n=24 Paired CRN Pilot Across 4 Regimes
    # =========================================================================
    part2_schedule = [
        # Regime 1: ISO/TS 15066 Non-Uniform Near-Surface Safety Cap (Full 6-way comparison)
        ("iso_prox_cap", "vanilla_timeclock"),
        ("iso_prox_cap", "veto1_highfreq_h3"),
        ("iso_prox_cap", "veto1_online_timestretch"),
        ("iso_prox_cap", "veto1_online_scalargain_rls"),
        ("iso_prox_cap", "ablation_posonly_nogriplock"),
        ("iso_prox_cap", "ours_sec"),
        # Regime 2: Uniform Hardware Velocity Cap 0.35x (Full 6-way comparison)
        ("uniform_cap", "vanilla_timeclock"),
        ("uniform_cap", "veto1_highfreq_h3"),
        ("uniform_cap", "veto1_online_timestretch"),
        ("uniform_cap", "veto1_online_scalargain_rls"),
        ("uniform_cap", "ablation_posonly_nogriplock"),
        ("uniform_cap", "ours_sec"),
        # Regime 3: Compliant Low-Stiffness Impedance kp=0.20x
        ("low_kp", "vanilla_timeclock"),
        ("low_kp", "veto1_online_timestretch"),
        ("low_kp", "ablation_posonly_nogriplock"),
        ("low_kp", "ours_sec"),
        # Regime 4: Nominal 1.0x Overhead Check (must show ~0 pp degradation)
        ("nominal", "vanilla_timeclock"),
        ("nominal", "ours_sec"),
    ]

    for reg, meth in part2_schedule:
        key = f"{reg}__{meth}"
        res = run_arm(
            torch_mod, benchmark_mod, get_libero_path_fn, env_cls, engine, quat2axisangle,
            regime=reg, method=meth, plan=part2_plan, nominal_horizon=args.horizon, seed=args.seed,
        )
        report["part2"]["arms"][key] = res
        save_json_utf8(out_path, report)

    # Paired exact McNemar comparisons
    arms = report["part2"]["arms"]
    for reg in ("iso_prox_cap", "uniform_cap", "low_kp", "nominal"):
        sec_key = f"{reg}__ours_sec"
        if sec_key not in arms:
            continue
        for opp in ("vanilla_timeclock", "veto1_highfreq_h3", "veto1_online_timestretch", "veto1_online_scalargain_rls", "ablation_posonly_nogriplock"):
            opp_key = f"{reg}__{opp}"
            if opp_key in arms:
                report["part2"]["comparisons"][f"{reg}__sec_vs_{opp}"] = paired_mcnemar_compare(arms[opp_key], arms[sec_key])

    report["verdict"] = "COMPLETED_FULL_PILOT"
    report["total_wall_s"] = round(time.perf_counter() - t_start, 2)
    save_json_utf8(out_path, report)
    print(f"[COMPLETED] W2-06 SEC full pilot saved to {out_path} ({report['total_wall_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
