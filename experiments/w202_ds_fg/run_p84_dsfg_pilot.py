#!/usr/bin/env python3
"""
Wave 2 Pilot P84 — W2-02: DS-FG (De-Shortcut Flow Guidance)
===========================================================
Zero-training, zero-privilege, strict FP32 closed-loop test on public 3D LIBERO-Object
(all 10 semantically unique tasks x 3 init states = 30 paired CRN episodes per condition).

Scientific Hypothesis (T1: Flow-Matching Inference Geometry):
  Under linear-OT flow matching x_t = (1-t)a + t*eps (openpi / LeRobot convention, t: 1 -> 0):
    v*(x_t, t | c) = (-t * grad log p_t(x_t | c) - x_t) / (1 - t).
  Because the affine shift -x_t / (1 - t) is condition-independent, subtracting the
  vision-blind prior velocity v_blind = v_theta(x_t, t | empty_I, s_t, l) cancels both the
  affine transport term and the memorized vision-blind spatial/proprioceptive prior, leaving
  the pure visual likelihood score gradient:
    v_DS(x_t, t) = v_full + w * (v_full - v_blind)  [applied strictly on active 7 action dims].

SAC Mandatory Pre-Flight Guarantees Built-In:
  1. Startup `state_l2_sensitivity` audit: prints exact ||v(I, s1, l) - v(I, s2, l)||_2 for
     each model so zero-state vs state-conditioned shortcuts are never misattributed.
  2. Strict physical validity assertions on every shifted / swapped episode (10-step dummy
     settle, |dz| < 1.5 cm, xy_bounce < 1.5 cm, min horizontal clearance >= 4.0 cm,
     initial check_success() == False, zero interpenetration).
  3. Built-in Veto-1 trivial baselines & IsoCompute fairness:
     - `blind_vision_probe` (quantifies exact memorization strength on Clean ID)
     - `vanilla_k10` (standard official K=10)
     - `vanilla_k20` (2x Expert NFE compute-matched reference)
     - `state_frozen_veto1` (3-line trivial baseline: freeze state_8 at t=0)
     - `wrist_only_veto1` (1-line trivial baseline: blank agentview, keep real wrist)
     - `dsfg_w{0.5,1.0,1.5}_k10` (full DS-FG)
     - `dsfg_w1.0_k5_iso` (SAC IsoCompute: K=5 dual-branch = exact 10 Expert NFE as Vanilla K=10)
  4. Strict paired CRN (exact same episode RNG per (task, init_idx)) + exact McNemar p-values +
     incremental JSON checkpointing after every completed condition.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = "/root/gpufree-data/vla_flow_tts"
sys.path.insert(0, os.path.join(ROOT, "exp_d3_conformal"))

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from pi05_probe import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    Pi05ProbeEngine,
    make_att_2d_masks,
    prepare_attention_masks_4d,
    quat2axisangle,
)
from smolvla_probe import SmolVLAProbeEngine
from lerobot.policies.smolvla.modeling_smolvla import (
    make_att_2d_masks as smol_make_att_2d_masks,
    pad_tensor as smol_pad_tensor,
)

# Deterministic 24-direction search (every 15 deg) for legal collision-free S01 XY translation
SHIFT_DIRS_24 = [
    (math.cos(2.0 * math.pi * k / 24.0), math.sin(2.0 * math.pi * k / 24.0))
    for k in range(24)
]

# Safe workspace XY bounds in LIBERO-Object (calibrated to floor workspace; physical settle & clearance still enforced)
WORKSPACE_XY_BOUNDS = (-0.28, 0.25, -0.32, 0.26)  # xmin, xmax, ymin, ymax
SETTLE_STEPS = 10
MAX_SETTLE_DZ = 0.015
MAX_SETTLE_XY_BOUNCE = 0.015
MIN_CLEARANCE_XY = 0.040
MAX_STEPS_OBJECT = 280
REPLAN_STEPS = 10
DUMMY_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]


def _jnt_qpos_start(env: OffScreenRenderEnv, jnt_name: str) -> int:
    addr = env.sim.model.get_joint_qpos_addr(jnt_name)
    return int(addr[0]) if isinstance(addr, (tuple, list)) else int(addr)


def _get_free_joints(env: OffScreenRenderEnv) -> dict[str, int]:
    out: dict[str, int] = {}
    for j in env.sim.model.joint_names:
        if j.endswith("_joint0"):
            out[j] = _jnt_qpos_start(env, j)
    return out


def _reset_and_apply_perturbation(
    env: OffScreenRenderEnv,
    init_state: np.ndarray,
    regime: str,
    shift_m: float = 0.10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Reset LIBERO environment to exact init_state, optionally apply S01 shift or S04 swap
    with SAC-mandated 10-step dummy physics settle and strict non-interpenetration assertions.
    Zero privilege: only sets MuJoCo initial layout before episode t=0; policy never sees meta.
    """
    env.reset()
    obs = env.set_init_state(init_state)

    ooi = list(getattr(env.env, "obj_of_interest", []))
    if not ooi:
        raise RuntimeError("Missing env.env.obj_of_interest")
    target_obj = ooi[0]
    receptacle_obj = ooi[1] if len(ooi) > 1 else ""
    target_jnt = f"{target_obj}_joint0"
    free_jnts = _get_free_joints(env)
    if target_jnt not in free_jnts:
        raise RuntimeError(f"Target joint {target_jnt} not in free_jnts={list(free_jnts.keys())}")

    t_addr = free_jnts[target_jnt]

    # First run official LIBERO 10-step dummy settle so all objects reach their true resting z on floor
    for _ in range(SETTLE_STEPS):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    assert not env.check_success(), "Clean init already satisfied success!"

    base_qpos = env.sim.data.qpos.copy()
    orig_target_xyz = base_qpos[t_addr : t_addr + 3].copy()

    if regime == "clean":
        meta = {
            "regime": "clean",
            "target_obj": target_obj,
            "orig_xyz": orig_target_xyz.round(4).tolist(),
            "placed_xyz": orig_target_xyz.round(4).tolist(),
            "settled_xyz": orig_target_xyz.round(4).tolist(),
            "applied_shift_cm": 0.0,
            "settle_xy_bounce_cm": 0.0,
            "settle_dz_cm": 0.0,
            "min_clearance_cm": 99.0,
            "swapped_with": None,
        }
        return obs, meta

    def _try_candidate(
        mod_fn,
        desc_meta: dict[str, Any],
        check_bounds: bool = True,
    ) -> tuple[bool, dict[str, Any] | None, dict[str, Any]]:
        # Restore exact post-settle equilibrium state before applying XY shift/swap
        env.sim.data.qpos[:] = base_qpos
        env.sim.data.qvel[:] = 0.0
        env.sim.forward()

        qpos = base_qpos.copy()
        qvel = np.zeros_like(env.sim.data.qvel)
        expected_xyz = mod_fn(qpos)
        # Check workspace XY bounds for target
        tx, ty, tz = float(expected_xyz[0]), float(expected_xyz[1]), float(expected_xyz[2])
        if check_bounds:
            xmin, xmax, ymin, ymax = WORKSPACE_XY_BOUNDS
            if not (xmin <= tx <= xmax and ymin <= ty <= ymax):
                return False, None, {"reject": f"out_of_bounds({tx:.3f},{ty:.3f})"}

        # Check horizontal clearance against all other free bodies BEFORE stepping
        min_clr = 999.0
        for jn, addr in free_jnts.items():
            if jn == target_jnt:
                continue
            other_xy = qpos[addr : addr + 2]
            d = float(np.linalg.norm(np.array([tx, ty]) - other_xy))
            if d < min_clr:
                min_clr = d
        if min_clr < MIN_CLEARANCE_XY:
            return False, None, {"reject": f"clearance_{min_clr:.3f}"}

        env.sim.data.qpos[:] = qpos
        env.sim.data.qvel[:] = qvel
        env.sim.forward()

        # Run 10-step dummy physics settle and verify stability & non-interpenetration
        cur_obs = None
        for _ in range(SETTLE_STEPS):
            cur_obs, _, _, _ = env.step(DUMMY_ACTION)

        settled_xyz = env.sim.data.qpos[t_addr : t_addr + 3].copy()
        dz = float(abs(settled_xyz[2] - tz))
        xy_bounce = float(np.linalg.norm(settled_xyz[:2] - np.array([tx, ty])))

        # Also verify no other free body exploded, fell, or bounced during settle
        max_other_dz = 0.0
        max_other_xy = 0.0
        for jn, addr in free_jnts.items():
            if jn == target_jnt:
                continue
            odz = float(abs(env.sim.data.qpos[addr + 2] - qpos[addr + 2]))
            oxy = float(np.linalg.norm(env.sim.data.qpos[addr : addr + 2] - qpos[addr : addr + 2]))
            if odz > max_other_dz:
                max_other_dz = odz
            if oxy > max_other_xy:
                max_other_xy = oxy

        # Re-check post-settle clearance
        post_min_clr = 999.0
        for jn, addr in free_jnts.items():
            if jn == target_jnt:
                continue
            d = float(np.linalg.norm(settled_xyz[:2] - env.sim.data.qpos[addr : addr + 2]))
            if d < post_min_clr:
                post_min_clr = d

        if (
            dz >= MAX_SETTLE_DZ
            or xy_bounce >= MAX_SETTLE_XY_BOUNCE
            or max_other_dz >= MAX_SETTLE_DZ
            or max_other_xy >= MAX_SETTLE_XY_BOUNCE
        ):
            return False, None, {
                "reject": f"unstable_dz={dz:.4f}_xy={xy_bounce:.4f}_odz={max_other_dz:.4f}_oxy={max_other_xy:.4f}"
            }
        if post_min_clr < MIN_CLEARANCE_XY:
            return False, None, {"reject": f"post_clearance_{post_min_clr:.3f}"}
        if env.check_success():
            return False, None, {"reject": "already_success"}

        meta_ok = {
            **desc_meta,
            "target_obj": target_obj,
            "orig_xyz": orig_target_xyz.round(4).tolist(),
            "placed_xyz": [round(tx, 4), round(ty, 4), round(tz, 4)],
            "settled_xyz": settled_xyz.round(4).tolist(),
            "applied_shift_cm": float(np.linalg.norm(settled_xyz[:2] - orig_target_xyz[:2]) * 100.0),
            "settle_xy_bounce_cm": round(xy_bounce * 100.0, 3),
            "settle_dz_cm": round(dz * 100.0, 3),
            "max_other_dz_cm": round(max_other_dz * 100.0, 3),
            "min_clearance_cm": round(post_min_clr * 100.0, 2),
        }
        return True, cur_obs, meta_ok

    if regime == "s01_shift":
        rejects: list[str] = []
        # Multi-ring search around requested shift_m across 24 directions (all SAC physical settle assertions strictly kept)
        radii = (shift_m, shift_m + 0.02, max(0.08, shift_m - 0.02), shift_m + 0.04, shift_m + 0.06, 0.07)
        for rad in radii:
            for dx_u, dy_u in SHIFT_DIRS_24:
                dx, dy = rad * dx_u, rad * dy_u

                def _shift_fn(qpos, _dx=dx, _dy=dy):
                    qpos[t_addr] = orig_target_xyz[0] + _dx
                    qpos[t_addr + 1] = orig_target_xyz[1] + _dy
                    return qpos[t_addr : t_addr + 3].copy()

                ok, cur_obs, m = _try_candidate(
                    _shift_fn,
                    {"regime": "s01_shift", "requested_shift_cm": round(rad * 100.0, 1), "swapped_with": None},
                    check_bounds=True,
                )
                if ok:
                    return cur_obs, m
                rejects.append(m.get("reject", "?"))
        raise RuntimeError(f"Failed legal S01 shift for {target_obj} (orig={orig_target_xyz.round(3).tolist()}): {rejects[:8]}")

    if regime == "s04_swap":
        rejects = []
        cands = []
        for jn, addr in free_jnts.items():
            obj_name = jn[: -len("_joint0")]
            if obj_name == target_obj or obj_name == receptacle_obj or "basket" in obj_name:
                continue
            d = float(np.linalg.norm(base_qpos[addr : addr + 2] - orig_target_xyz[:2]))
            cands.append((d, jn, addr, obj_name))
        cands.sort(key=lambda x: (0 if x[0] >= 0.12 else 1, abs(x[0] - 0.18)))
        for dist_m, d_jnt, d_addr, d_name in cands:
            def _swap_fn(qpos, _d_addr=d_addr):
                tx0, ty0 = float(qpos[t_addr]), float(qpos[t_addr + 1])
                dx0, dy0 = float(qpos[_d_addr]), float(qpos[_d_addr + 1])
                qpos[t_addr], qpos[t_addr + 1] = dx0, dy0
                qpos[_d_addr], qpos[_d_addr + 1] = tx0, ty0
                return qpos[t_addr : t_addr + 3].copy()

            ok, cur_obs, m = _try_candidate(
                _swap_fn,
                {"regime": "s04_swap", "requested_shift_cm": round(dist_m * 100.0, 1), "swapped_with": d_name},
                check_bounds=False,
            )
            if ok:
                return cur_obs, m
            rejects.append(f"{d_name}:{m.get('reject', '?')}")
        raise RuntimeError(f"Failed legal S04 swap for {target_obj}: {rejects}")

    raise ValueError(f"Unknown regime: {regime}")


def _extract_obs(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    state_8 = np.concatenate(
        [
            obs["robot0_eef_pos"],
            quat2axisangle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        ]
    ).astype(np.float32)
    return img, wrist, state_8


class Pi05DSFGRunner:
    """Strict FP32 Pi0.5 (3.3B) runner with exact DS-FG, Veto-1 baselines, and state sensitivity audit."""

    def __init__(self, model_path: str, tokenizer_path: str) -> None:
        self.eng = Pi05ProbeEngine(model_path=model_path, tokenizer_path=tokenizer_path)
        self.policy = self.eng.policy.to(device=self.eng.device, dtype=torch.float32).eval()
        for name, p in self.policy.named_parameters():
            assert p.dtype == torch.float32, f"Non-FP32 param in Pi0.5: {name} ({p.dtype})"
        self.model = self.eng.model
        self.device = self.eng.device
        self.action_dim = self.eng.action_dim
        self.chunk_size = self.eng.chunk_size
        self.max_action_dim = self.eng.max_action_dim

    @torch.no_grad()
    def _prefill_prefix(
        self, img_hwc: np.ndarray, wrist_hwc: np.ndarray, state_8: np.ndarray, prompt: str
    ) -> tuple[Any, torch.Tensor]:
        batch = self.eng._obs_to_batch(img_hwc, wrist_hwc, state_8, prompt)
        images, img_masks = self.policy._preprocess_images(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att4d = prepare_attention_masks_4d(att2d)
        self.model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, past_key_values = self.model.paligemma_with_expert.forward(
            attention_mask=att4d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        return past_key_values, prefix_pad_masks

    @torch.no_grad()
    def audit_state_sensitivity(
        self, img: np.ndarray, wrist: np.ndarray, state_8: np.ndarray, prompt: str
    ) -> dict[str, float]:
        """SAC P0 requirement: measure exact ||v(I, s1, l) - v(I, s2, l)||_2 and ||v(I, s, l) - v(gray, s, l)||_2."""
        s2 = state_8.copy()
        s2[0] += 0.15
        s2[1] -= 0.15
        gray_img = np.full_like(img, 128, dtype=np.uint8)
        gray_wrist = np.full_like(wrist, 128, dtype=np.uint8)

        g = torch.Generator(device=self.device)
        g.manual_seed(999)
        x1 = torch.randn((1, self.chunk_size, self.max_action_dim), generator=g, device=self.device, dtype=torch.float32)
        t1 = torch.ones((1,), dtype=torch.float32, device=self.device)

        kv1, pm1 = self._prefill_prefix(img, wrist, state_8, prompt)
        v1 = self.model.denoise_step(prefix_pad_masks=pm1, past_key_values=kv1, x_t=x1, timestep=t1)

        kv2, pm2 = self._prefill_prefix(img, wrist, s2, prompt)
        v2 = self.model.denoise_step(prefix_pad_masks=pm2, past_key_values=kv2, x_t=x1, timestep=t1)

        kv_b, pm_b = self._prefill_prefix(gray_img, gray_wrist, state_8, prompt)
        v_b = self.model.denoise_step(prefix_pad_masks=pm_b, past_key_values=kv_b, x_t=x1, timestep=t1)

        v1_act = v1[:, :REPLAN_STEPS, : self.action_dim]
        v2_act = v2[:, :REPLAN_STEPS, : self.action_dim]
        vb_act = v_b[:, :REPLAN_STEPS, : self.action_dim]
        return {
            "state_l2_sensitivity": float(torch.linalg.norm(v1_act - v2_act).item()),
            "vision_l2_sensitivity": float(torch.linalg.norm(v1_act - vb_act).item()),
            "v_full_l2_norm": float(torch.linalg.norm(v1_act).item()),
            "v_blind_l2_norm": float(torch.linalg.norm(vb_act).item()),
            "v_full_blind_cosine": float(
                torch.nn.functional.cosine_similarity(v1_act.reshape(1, -1), vb_act.reshape(1, -1)).item()
            ),
        }

    @torch.no_grad()
    def infer(
        self,
        img: np.ndarray,
        wrist: np.ndarray,
        state_8: np.ndarray,
        prompt: str,
        episode_rng: torch.Generator,
        method: str,
        state_init: np.ndarray,
        blind_cache: dict[str, Any],
        state_sensitive: bool,
    ) -> tuple[np.ndarray, float, dict[str, float]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        gray_img = np.full_like(img, 128, dtype=np.uint8)
        gray_wrist = np.full_like(wrist, 128, dtype=np.uint8)

        # Parse method configuration
        k_steps = 10
        guidance_w = 0.0
        guide_dims = self.action_dim  # 7 (all active dims) or 6 (pose-only, keep gripper v_full untouched)
        use_img = img
        use_wrist = wrist
        use_state = state_8

        if method == "vanilla_k10":
            k_steps = 10
        elif method == "vanilla_k20":
            k_steps = 20
        elif method == "blind_vision_probe":
            k_steps = 10
            use_img, use_wrist = gray_img, gray_wrist
        elif method == "state_frozen_veto1":
            k_steps = 10
            use_state = state_init
        elif method == "wrist_only_veto1":
            k_steps = 10
            use_img = gray_img
        elif method == "dsfg_w1.0_k10":
            k_steps, guidance_w, guide_dims = 10, 1.0, self.action_dim
        elif method == "dsfg_w1.5_k10":
            k_steps, guidance_w, guide_dims = 10, 1.5, self.action_dim
        elif method == "dsfg_w1.0_k5_iso":
            k_steps, guidance_w, guide_dims = 5, 1.0, self.action_dim
        elif method == "dsfg_pose6_w1.0_k5_iso":
            k_steps, guidance_w, guide_dims = 5, 1.0, 6
        elif method == "dsfg_pose6_w1.0_k10":
            k_steps, guidance_w, guide_dims = 10, 1.0, 6
        else:
            raise ValueError(f"Unknown method: {method}")

        noise = torch.randn(
            (1, self.chunk_size, self.max_action_dim),
            generator=episode_rng,
            device=self.device,
            dtype=torch.float32,
        )
        kv_full, pm_full = self._prefill_prefix(use_img, use_wrist, use_state, prompt)

        kv_blind, pm_blind = None, None
        if guidance_w > 0.0:
            # If model is 0-state sensitive, exact blind prefix KV is invariant across episode steps!
            if (not state_sensitive) and ("kv" in blind_cache):
                kv_blind, pm_blind = blind_cache["kv"], blind_cache["pm"]
            else:
                kv_blind, pm_blind = self._prefill_prefix(gray_img, gray_wrist, use_state, prompt)
                if not state_sensitive:
                    blind_cache["kv"] = kv_blind
                    blind_cache["pm"] = pm_blind

        dt = -1.0 / k_steps
        x_t = noise
        delta_norms: list[float] = []
        capped_steps = 0

        for step in range(k_steps):
            t_val = 1.0 + step * dt
            t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)
            v_full = self.model.denoise_step(
                prefix_pad_masks=pm_full,
                past_key_values=kv_full,
                x_t=x_t,
                timestep=t_tensor,
            )
            if guidance_w > 0.0:
                v_blind = self.model.denoise_step(
                    prefix_pad_masks=pm_blind,
                    past_key_values=kv_blind,
                    x_t=x_t,
                    timestep=t_tensor,
                )
                # Apply contrastive guidance strictly on `guide_dims` (6=pose-only or 7=pose+gripper); padded dims untouched
                dv_act = v_full[:, :, :guide_dims] - v_blind[:, :, :guide_dims]
                dv_norm = float(torch.linalg.norm(dv_act).item())
                vf_norm = float(torch.linalg.norm(v_full[:, :, :guide_dims]).item()) + 1e-6
                delta_norms.append(dv_norm)
                scaled_dv = guidance_w * dv_act
                # Trust-region cap: ||w * dv|| <= 2.0 * ||v_full|| to prevent velocity explosion
                cap_lim = 2.0 * vf_norm
                s_norm = float(torch.linalg.norm(scaled_dv).item())
                if s_norm > cap_lim:
                    scaled_dv = scaled_dv * (cap_lim / (s_norm + 1e-8))
                    capped_steps += 1
                v_use = v_full.clone()
                v_use[:, :, :guide_dims] = v_full[:, :, :guide_dims] + scaled_dv
            else:
                v_use = v_full

            x_t = x_t + dt * v_use

        actions_np = self.eng._unnormalize_batch(x_t)[0]
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        diag = {
            "mean_dv_norm": float(np.mean(delta_norms)) if delta_norms else 0.0,
            "capped_frac": float(capped_steps / max(1, k_steps)),
        }
        return actions_np, ms, diag


class SmolVLADSFGRunner:
    """Strict FP32 SmolVLA (0.45B) runner with exact DS-FG, Veto-1 baselines, and state sensitivity audit."""

    def __init__(self, model_path: str) -> None:
        self.eng = SmolVLAProbeEngine(model_path=model_path)
        self.policy = self.eng.policy.to(device=self.eng.device, dtype=torch.float32).eval()
        for name, p in self.policy.named_parameters():
            assert p.dtype == torch.float32, f"Non-FP32 param in SmolVLA: {name} ({p.dtype})"
        self.model = self.policy.model
        self.device = self.eng.device
        self.action_dim = self.eng.action_dim
        self.chunk_size = self.eng.chunk_size
        self.max_action_dim = self.eng.max_action_dim

    @torch.no_grad()
    def _prefill_prefix(
        self, img_hwc: np.ndarray, wrist_hwc: np.ndarray, state_8: np.ndarray, prompt: str
    ) -> tuple[Any, torch.Tensor]:
        batch = self.eng._obs_to_batch(img_hwc, wrist_hwc, state_8, prompt)
        images, img_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        prefix_embs, prefix_pad_masks, prefix_att_masks, _ = self.eng._embed_prefix_and_vis_feat(
            images, img_masks, lang_tokens, lang_masks, state
        )
        prefix_att_2d = smol_make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = self.model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d,
            position_ids=prefix_pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.model.config.use_cache,
        )
        return past_key_values, prefix_pad_masks

    @torch.no_grad()
    def _denoise_step(self, pm: torch.Tensor, kv: Any, x_t: torch.Tensor, t_tensor: torch.Tensor) -> torch.Tensor:
        return self.model.denoise_step(
            x_t=x_t,
            prefix_pad_masks=pm,
            past_key_values=kv,
            timestep=t_tensor,
        )

    @torch.no_grad()
    def _unnormalize(self, x_t: torch.Tensor) -> np.ndarray:
        return self.eng._unnormalize_batch(x_t)[0]

    @torch.no_grad()
    def audit_state_sensitivity(
        self, img: np.ndarray, wrist: np.ndarray, state_8: np.ndarray, prompt: str
    ) -> dict[str, float]:
        s2 = state_8.copy()
        s2[0] += 0.15
        s2[1] -= 0.15
        gray_img = np.full_like(img, 128, dtype=np.uint8)
        gray_wrist = np.full_like(wrist, 128, dtype=np.uint8)

        g = torch.Generator(device=self.device)
        g.manual_seed(999)
        x1 = torch.randn((1, self.chunk_size, self.max_action_dim), generator=g, device=self.device, dtype=torch.float32)
        t1 = torch.ones((1,), dtype=torch.float32, device=self.device)

        kv1, pm1 = self._prefill_prefix(img, wrist, state_8, prompt)
        v1 = self._denoise_step(pm1, kv1, x1, t1)

        kv2, pm2 = self._prefill_prefix(img, wrist, s2, prompt)
        v2 = self._denoise_step(pm2, kv2, x1, t1)

        kv_b, pm_b = self._prefill_prefix(gray_img, gray_wrist, state_8, prompt)
        v_b = self._denoise_step(pm_b, kv_b, x1, t1)

        v1_act = v1[:, :REPLAN_STEPS, : self.action_dim]
        v2_act = v2[:, :REPLAN_STEPS, : self.action_dim]
        vb_act = v_b[:, :REPLAN_STEPS, : self.action_dim]
        return {
            "state_l2_sensitivity": float(torch.linalg.norm(v1_act - v2_act).item()),
            "vision_l2_sensitivity": float(torch.linalg.norm(v1_act - vb_act).item()),
            "v_full_l2_norm": float(torch.linalg.norm(v1_act).item()),
            "v_blind_l2_norm": float(torch.linalg.norm(vb_act).item()),
            "v_full_blind_cosine": float(
                torch.nn.functional.cosine_similarity(v1_act.reshape(1, -1), vb_act.reshape(1, -1)).item()
            ),
        }

    @torch.no_grad()
    def infer(
        self,
        img: np.ndarray,
        wrist: np.ndarray,
        state_8: np.ndarray,
        prompt: str,
        episode_rng: torch.Generator,
        method: str,
        state_init: np.ndarray,
        blind_cache: dict[str, Any],
        state_sensitive: bool,
    ) -> tuple[np.ndarray, float, dict[str, float]]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        gray_img = np.full_like(img, 128, dtype=np.uint8)
        gray_wrist = np.full_like(wrist, 128, dtype=np.uint8)

        k_steps = 10
        guidance_w = 0.0
        guide_dims = self.action_dim
        use_img, use_wrist, use_state = img, wrist, state_8

        if method == "vanilla_k10":
            k_steps = 10
        elif method == "vanilla_k20":
            k_steps = 20
        elif method == "blind_vision_probe":
            k_steps = 10
            use_img, use_wrist = gray_img, gray_wrist
        elif method == "state_frozen_veto1":
            k_steps = 10
            use_state = state_init
        elif method == "wrist_only_veto1":
            k_steps = 10
            use_img = gray_img
        elif method == "dsfg_w1.0_k10":
            k_steps, guidance_w, guide_dims = 10, 1.0, self.action_dim
        elif method == "dsfg_w1.5_k10":
            k_steps, guidance_w, guide_dims = 10, 1.5, self.action_dim
        elif method == "dsfg_w1.0_k5_iso":
            k_steps, guidance_w, guide_dims = 5, 1.0, self.action_dim
        elif method == "dsfg_pose6_w1.0_k5_iso":
            k_steps, guidance_w, guide_dims = 5, 1.0, 6
        elif method == "dsfg_pose6_w1.0_k10":
            k_steps, guidance_w, guide_dims = 10, 1.0, 6
        else:
            raise ValueError(f"Unknown method: {method}")

        noise = torch.randn(
            (1, self.chunk_size, self.max_action_dim),
            generator=episode_rng,
            device=self.device,
            dtype=torch.float32,
        )
        kv_full, pm_full = self._prefill_prefix(use_img, use_wrist, use_state, prompt)

        kv_blind, pm_blind = None, None
        if guidance_w > 0.0:
            if (not state_sensitive) and ("kv" in blind_cache):
                kv_blind, pm_blind = blind_cache["kv"], blind_cache["pm"]
            else:
                kv_blind, pm_blind = self._prefill_prefix(gray_img, gray_wrist, use_state, prompt)
                if not state_sensitive:
                    blind_cache["kv"] = kv_blind
                    blind_cache["pm"] = pm_blind

        dt = -1.0 / k_steps
        x_t = noise
        delta_norms: list[float] = []
        capped_steps = 0

        for step in range(k_steps):
            t_val = 1.0 + step * dt
            t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)
            v_full = self._denoise_step(pm_full, kv_full, x_t, t_tensor)
            if guidance_w > 0.0:
                v_blind = self._denoise_step(pm_blind, kv_blind, x_t, t_tensor)
                dv_act = v_full[:, :, :guide_dims] - v_blind[:, :, :guide_dims]
                dv_norm = float(torch.linalg.norm(dv_act).item())
                vf_norm = float(torch.linalg.norm(v_full[:, :, :guide_dims]).item()) + 1e-6
                delta_norms.append(dv_norm)
                scaled_dv = guidance_w * dv_act
                cap_lim = 2.0 * vf_norm
                s_norm = float(torch.linalg.norm(scaled_dv).item())
                if s_norm > cap_lim:
                    scaled_dv = scaled_dv * (cap_lim / (s_norm + 1e-8))
                    capped_steps += 1
                v_use = v_full.clone()
                v_use[:, :, :guide_dims] = v_full[:, :, :guide_dims] + scaled_dv
            else:
                v_use = v_full
            x_t = x_t + dt * v_use

        actions_np = self._unnormalize(x_t)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        diag = {
            "mean_dv_norm": float(np.mean(delta_norms)) if delta_norms else 0.0,
            "capped_frac": float(capped_steps / max(1, k_steps)),
        }
        return actions_np, ms, diag


def _exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return float(min(1.0, 2.0 * cdf))


def _evaluate_condition(
    runner: Pi05DSFGRunner | SmolVLADSFGRunner,
    bm: Any,
    regime: str,
    method: str,
    n_tasks: int,
    inits_per_task: int,
    seed_base: int,
    state_sensitive: bool,
) -> dict[str, Any]:
    episodes = []
    t_cond0 = time.perf_counter()

    for tid in range(n_tasks):
        task = bm.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        init_states = bm.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(0)

        for init_idx in range(inits_per_task):
            obs, meta = _reset_and_apply_perturbation(env, init_states[init_idx], regime=regime, shift_m=0.10)
            img0, wrist0, state_init = _extract_obs(obs)

            # Bit-exact paired CRN RNG keyed strictly by (tid, init_idx, seed_base)
            ep_seed = seed_base + tid * 100 + init_idx
            ep_rng = torch.Generator(device=runner.device)
            ep_rng.manual_seed(ep_seed)
            blind_cache: dict[str, Any] = {}

            # Track closest EEF XY distance to NEW target slot vs OLD memorized slot (diagnostic only, never fed to policy)
            orig_xy = np.array(meta["orig_xyz"][:2], dtype=np.float32)
            new_xy = np.array(meta["settled_xyz"][:2], dtype=np.float32)
            min_dist_new = 999.0
            min_dist_old = 999.0

            done = False
            success = False
            steps = 0
            replan_ms: list[float] = []
            dv_norms: list[float] = []
            cap_fracs: list[float] = []
            chunk_buf: np.ndarray | None = None
            buf_ptr = 0

            while steps < MAX_STEPS_OBJECT:
                if chunk_buf is None or buf_ptr >= REPLAN_STEPS:
                    img, wrist, state_8 = _extract_obs(obs)
                    chunk_buf, ms, diag = runner.infer(
                        img=img,
                        wrist=wrist,
                        state_8=state_8,
                        prompt=task.language,
                        episode_rng=ep_rng,
                        method=method,
                        state_init=state_init,
                        blind_cache=blind_cache,
                        state_sensitive=state_sensitive,
                    )
                    replan_ms.append(ms)
                    dv_norms.append(diag["mean_dv_norm"])
                    cap_fracs.append(diag["capped_frac"])
                    buf_ptr = 0

                act = np.clip(chunk_buf[buf_ptr], -1.0, 1.0).tolist()
                buf_ptr += 1
                obs, _, done, _ = env.step(act)
                steps += 1

                eef_xy = obs["robot0_eef_pos"][:2]
                d_new = float(np.linalg.norm(eef_xy - new_xy))
                d_old = float(np.linalg.norm(eef_xy - orig_xy))
                if d_new < min_dist_new:
                    min_dist_new = d_new
                if d_old < min_dist_old:
                    min_dist_old = d_old

                if env.check_success():
                    success = True
                    break
                if done:
                    break

            episodes.append(
                {
                    "task_id": tid,
                    "init_idx": init_idx,
                    "ep_key": f"t{tid}_i{init_idx}",
                    "success": bool(success),
                    "steps": int(steps),
                    "mean_replan_ms": round(float(np.mean(replan_ms)), 2) if replan_ms else 0.0,
                    "mean_dv_norm": round(float(np.mean(dv_norms)), 4) if dv_norms else 0.0,
                    "mean_cap_frac": round(float(np.mean(cap_fracs)), 4) if cap_fracs else 0.0,
                    "min_eef_dist_new_cm": round(min_dist_new * 100.0, 2),
                    "min_eef_dist_old_cm": round(min_dist_old * 100.0, 2),
                    "pert_meta": meta,
                }
            )
        env.close()

    n_ok = sum(1 for e in episodes if e["success"])
    n_tot = len(episodes)
    sr = 100.0 * n_ok / max(1, n_tot)
    avg_ms = float(np.mean([e["mean_replan_ms"] for e in episodes]))
    avg_new_cm = float(np.mean([e["min_eef_dist_new_cm"] for e in episodes]))
    avg_old_cm = float(np.mean([e["min_eef_dist_old_cm"] for e in episodes]))
    elapsed = time.perf_counter() - t_cond0

    print(
        f"  [{regime:9s} | {method:18s}] SR={sr:5.1f}% ({n_ok:2d}/{n_tot}) | "
        f"ms/replan={avg_ms:6.1f} | minDist(new/old)={avg_new_cm:4.1f}/{avg_old_cm:4.1f}cm | {elapsed:5.1f}s",
        flush=True,
    )
    return {
        "regime": regime,
        "method": method,
        "n_success": n_ok,
        "n_total": n_tot,
        "sr_pct": round(sr, 2),
        "mean_replan_ms": round(avg_ms, 2),
        "mean_min_dist_new_cm": round(avg_new_cm, 2),
        "mean_min_dist_old_cm": round(avg_old_cm, 2),
        "elapsed_s": round(elapsed, 2),
        "episodes": episodes,
    }


def _paired_summary(results_map: dict[str, dict[str, Any]], regime: str, ref_method: str = "vanilla_k10") -> dict[str, Any]:
    ref_key = f"{regime}__{ref_method}"
    if ref_key not in results_map:
        return {}
    ref_eps = {e["ep_key"]: e["success"] for e in results_map[ref_key]["episodes"]}
    summary = {}
    for k, v in results_map.items():
        if not k.startswith(f"{regime}__"):
            continue
        m = v["method"]
        cur_eps = {e["ep_key"]: e["success"] for e in v["episodes"]}
        wins = sum(1 for ek, ok in cur_eps.items() if ok and not ref_eps[ek])
        losses = sum(1 for ek, ok in cur_eps.items() if (not ok) and ref_eps[ek])
        p = _exact_mcnemar_p(wins, losses)
        delta_pp = round(v["sr_pct"] - results_map[ref_key]["sr_pct"], 2)
        summary[m] = {
            "sr_pct": v["sr_pct"],
            "delta_vs_vanilla_pp": delta_pp,
            "wins": wins,
            "losses": losses,
            "mcnemar_p": round(p, 6),
            "mean_replan_ms": v["mean_replan_ms"],
        }
    return summary


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def verify_all_perturbations(n_tasks: int, inits_per_task: int) -> dict[str, Any]:
    """Fast pre-flight physical settle verification for all (task, init) S01 & S04 placements."""
    t0 = time.perf_counter()
    bm = benchmark.get_benchmark_dict()["libero_object"]()
    stats: dict[str, list[float]] = {"s01_shift_cm": [], "s04_swap_cm": [], "min_clr_cm": [], "max_bounce_cm": []}
    for tid in range(n_tasks):
        task = bm.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        init_states = bm.get_task_init_states(tid)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
        env.seed(0)
        for init_idx in range(inits_per_task):
            _, m1 = _reset_and_apply_perturbation(env, init_states[init_idx], regime="s01_shift", shift_m=0.10)
            _, m4 = _reset_and_apply_perturbation(env, init_states[init_idx], regime="s04_swap", shift_m=0.10)
            stats["s01_shift_cm"].append(m1["applied_shift_cm"])
            stats["s04_swap_cm"].append(m4["applied_shift_cm"])
            stats["min_clr_cm"].extend([m1["min_clearance_cm"], m4["min_clearance_cm"]])
            stats["max_bounce_cm"].extend([m1["settle_xy_bounce_cm"], m4["settle_xy_bounce_cm"]])
        env.close()
    summary = {
        "verified_pairs": n_tasks * inits_per_task,
        "s01_mean_shift_cm": round(float(np.mean(stats["s01_shift_cm"])), 2),
        "s04_mean_shift_cm": round(float(np.mean(stats["s04_swap_cm"])), 2),
        "global_min_clearance_cm": round(float(np.min(stats["min_clr_cm"])), 2),
        "global_max_bounce_cm": round(float(np.max(stats["max_bounce_cm"])), 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[PREFLIGHT PHYSICS VERIFIED] {summary}", flush=True)
    return summary


def run_backbone(
    backbone_name: str,
    runner: Pi05DSFGRunner | SmolVLADSFGRunner,
    out_json: Path,
    n_tasks: int,
    inits_per_task: int,
    seed_base: int,
    anchor_plan: list[tuple[str, str]],
    followup_plan: list[tuple[str, list[str]]],
    enforce_gate_a: bool = False,
    gate_a_min_drop_pp: float = 20.0,
) -> tuple[dict[str, Any], bool]:
    bm = benchmark.get_benchmark_dict()["libero_object"]()

    # Load partial checkpoint if resuming
    data: dict[str, Any] = {}
    if out_json.exists():
        data = json.loads(out_json.read_text(encoding="utf-8"))
    results_map: dict[str, dict[str, Any]] = data.get("conditions", {})

    # SAC P0 Startup Audit: exact state_l2_sensitivity and vision_l2_sensitivity
    t0 = bm.get_task(0)
    bddl0 = os.path.join(get_libero_path("bddl_files"), t0.problem_folder, t0.bddl_file)
    env0 = OffScreenRenderEnv(bddl_file_name=bddl0, camera_heights=256, camera_widths=256)
    env0.seed(0)
    obs0, _ = _reset_and_apply_perturbation(env0, bm.get_task_init_states(0)[0], regime="clean")
    img0, wrist0, st0 = _extract_obs(obs0)
    sens = runner.audit_state_sensitivity(img0, wrist0, st0, t0.language)
    env0.close()
    state_sensitive = sens["state_l2_sensitivity"] > 1e-4

    print(f"\n==================== {backbone_name} STARTUP SENSITIVITY AUDIT ====================", flush=True)
    print(f"  state_l2_sensitivity  = {sens['state_l2_sensitivity']:.6f} (state_sensitive={state_sensitive})", flush=True)
    print(f"  vision_l2_sensitivity = {sens['vision_l2_sensitivity']:.6f}", flush=True)
    print(f"  v_full_l2_norm        = {sens['v_full_l2_norm']:.4f} | v_blind_l2_norm = {sens['v_blind_l2_norm']:.4f}", flush=True)
    print(f"  cos(v_full, v_blind)  = {sens['v_full_blind_cosine']:.4f}", flush=True)
    print("===================================================================================\n", flush=True)

    data["backbone"] = backbone_name
    data["dtype"] = "float32"
    data["suite"] = "libero_object"
    data["n_tasks"] = n_tasks
    data["inits_per_task"] = inits_per_task
    data["seed_base"] = seed_base
    data["startup_sensitivity_audit"] = {**sens, "state_sensitive": state_sensitive}
    data["conditions"] = results_map

    all_regimes = sorted({r for r, _ in anchor_plan} | {r for r, _ in followup_plan})

    def _run_one(regime: str, m: str) -> None:
        key = f"{regime}__{m}"
        if key in results_map and results_map[key].get("n_total") == n_tasks * inits_per_task:
            print(f"  [RESUME SKIP] {key} already complete (SR={results_map[key]['sr_pct']}%)", flush=True)
            return
        res = _evaluate_condition(
            runner=runner,
            bm=bm,
            regime=regime,
            method=m,
            n_tasks=n_tasks,
            inits_per_task=inits_per_task,
            seed_base=seed_base,
            state_sensitive=state_sensitive,
        )
        results_map[key] = res
        data["paired_summaries"] = {r: _paired_summary(results_map, r) for r in all_regimes}
        _atomic_write_json(out_json, data)

    # Phase 1: 15-min Phenomenon Anchors (Gate A hard early-stop)
    print(f"=== [{backbone_name}] PHASE 1: ANCHOR PHENOMENON PROBE ({len(anchor_plan)} conditions) ===", flush=True)
    for regime, m in anchor_plan:
        _run_one(regime, m)

    if enforce_gate_a:
        clean_sr = float(results_map["clean__vanilla_k10"]["sr_pct"])
        blind_sr = float(results_map["clean__blind_vision_probe"]["sr_pct"])
        s01_sr = float(results_map["s01_shift__vanilla_k10"]["sr_pct"])
        s04_sr = float(results_map["s04_swap__vanilla_k10"]["sr_pct"])
        drop_s01 = round(clean_sr - s01_sr, 2)
        drop_s04 = round(clean_sr - s04_sr, 2)
        max_drop = max(drop_s01, drop_s04)
        data["gate_a_audit"] = {
            "clean_vanilla_sr": clean_sr,
            "clean_blind_sr": blind_sr,
            "s01_vanilla_sr": s01_sr,
            "s04_vanilla_sr": s04_sr,
            "drop_s01_pp": drop_s01,
            "drop_s04_pp": drop_s04,
            "max_drop_pp": max_drop,
            "threshold_pp": gate_a_min_drop_pp,
            "passed": bool(max_drop >= gate_a_min_drop_pp),
        }
        print(
            f"\n[GATE A AUDIT] clean={clean_sr:.1f}% | blind={blind_sr:.1f}% | "
            f"S01={s01_sr:.1f}% (drop {drop_s01:+.1f}pp) | S04={s04_sr:.1f}% (drop {drop_s04:+.1f}pp) | "
            f"max_drop={max_drop:.1f}pp (gate >= {gate_a_min_drop_pp:.1f}pp)",
            flush=True,
        )
        if max_drop < gate_a_min_drop_pp:
            data["verdict"] = "STOP_VETO2_PI05_SHIFT_IMMUNE"
            _atomic_write_json(out_json, data)
            print(f"[GATE A EARLY-STOP] {data['verdict']} — exiting immediately to save GPU!", flush=True)
            return data, False
        _atomic_write_json(out_json, data)

    # Phase 2: Full Veto-1 Baselines + DS-FG + IsoCompute
    print(f"\n=== [{backbone_name}] PHASE 2: FULL VETO-1 + DS-FG + ISOCOMPUTE EVALUATION ===", flush=True)
    for regime, methods in followup_plan:
        print(
            f"--- [{backbone_name}] Regime: {regime} ({n_tasks} tasks x {inits_per_task} inits = {n_tasks*inits_per_task} eps) ---",
            flush=True,
        )
        for m in methods:
            _run_one(regime, m)

    # Evaluate Gate B on shifted regimes (best DS-FG vs Vanilla)
    best_gain = -999.0
    best_desc = ""
    for reg in ("s01_shift", "s04_swap"):
        ps = data.get("paired_summaries", {}).get(reg, {})
        for m, info in ps.items():
            if m.startswith("dsfg_"):
                g = float(info["delta_vs_vanilla_pp"])
                if g > best_gain:
                    best_gain = g
                    best_desc = f"{reg}__{m} ({g:+.2f}pp, p={info['mcnemar_p']})"
    data["gate_b_summary"] = {"best_dsfg_vs_vanilla_pp": round(best_gain, 2), "best_condition": best_desc}
    if best_gain >= 7.0:
        data["verdict"] = "PASS_PRELIMINARY_DSFG_GO"
    elif best_gain >= 5.0:
        data["verdict"] = "BORDERLINE_CHECK_CROSS_BACKBONE"
    else:
        data["verdict"] = "STOP_VETO4_DSFG_NO_LIFT"
    _atomic_write_json(out_json, data)
    print(f"[GATE B SUMMARY] {backbone_name}: {data['verdict']} | best={best_desc}", flush=True)
    return data, (best_gain >= 5.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="/root/gpufree-data/vla_flow_tts/exp_w202_dsfg/results")
    ap.add_argument("--n_tasks", type=int, default=10)
    ap.add_argument("--inits_per_task", type=int, default=3)
    ap.add_argument("--seed_base", type=int, default=202700)
    ap.add_argument("--backbones", nargs="+", default=["pi05", "smolvla"])
    ap.add_argument("--skip_preflight", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_preflight:
        preflight = verify_all_perturbations(args.n_tasks, args.inits_per_task)
        _atomic_write_json(out_dir / "p84_preflight_physics.json", preflight)

    anchor_plan = [
        ("clean", "vanilla_k10"),
        ("clean", "blind_vision_probe"),
        ("s01_shift", "vanilla_k10"),
        ("s04_swap", "vanilla_k10"),
    ]

    pi05_followup = [
        ("clean", ["state_frozen_veto1", "dsfg_pose6_w1.0_k5_iso", "dsfg_w1.0_k5_iso"]),
        (
            "s01_shift",
            [
                "vanilla_k20",
                "state_frozen_veto1",
                "wrist_only_veto1",
                "dsfg_pose6_w1.0_k5_iso",
                "dsfg_w1.0_k5_iso",
                "dsfg_pose6_w1.0_k10",
                "dsfg_w1.0_k10",
                "dsfg_w1.5_k10",
            ],
        ),
        (
            "s04_swap",
            [
                "vanilla_k20",
                "state_frozen_veto1",
                "wrist_only_veto1",
                "dsfg_pose6_w1.0_k5_iso",
                "dsfg_w1.0_k5_iso",
                "dsfg_pose6_w1.0_k10",
                "dsfg_w1.0_k10",
                "dsfg_w1.5_k10",
            ],
        ),
    ]

    smol_followup = [
        ("clean", ["state_frozen_veto1", "dsfg_pose6_w1.0_k5_iso"]),
        ("s01_shift", ["state_frozen_veto1", "wrist_only_veto1", "dsfg_pose6_w1.0_k5_iso", "dsfg_w1.0_k10"]),
        ("s04_swap", ["state_frozen_veto1", "wrist_only_veto1", "dsfg_pose6_w1.0_k5_iso", "dsfg_w1.0_k10"]),
    ]

    proceed_smol = True
    if "pi05" in args.backbones:
        runner = Pi05DSFGRunner(
            model_path=f"{ROOT}/models/pi05_libero_base",
            tokenizer_path=f"{ROOT}/models/paligemma_tokenizer/tokenizer.model",
        )
        _, proceed_smol = run_backbone(
            backbone_name="pi05_libero_base_3.3B",
            runner=runner,
            out_json=out_dir / "p84_dsfg_pi05.json",
            n_tasks=args.n_tasks,
            inits_per_task=args.inits_per_task,
            seed_base=args.seed_base,
            anchor_plan=anchor_plan,
            followup_plan=pi05_followup,
            enforce_gate_a=True,
            gate_a_min_drop_pp=20.0,
        )
        del runner
        torch.cuda.empty_cache()

    if "smolvla" in args.backbones:
        if not proceed_smol:
            print("[EARLY-STOP] Skipping SmolVLA because Pi0.5 (3.3B) did not pass Gate A/B (Veto 2/4).", flush=True)
        else:
            runner = SmolVLADSFGRunner(model_path=f"{ROOT}/models/smolvla_libero")
            run_backbone(
                backbone_name="smolvla_libero_0.45B",
                runner=runner,
                out_json=out_dir / "p84_dsfg_smolvla.json",
                n_tasks=args.n_tasks,
                inits_per_task=args.inits_per_task,
                seed_base=args.seed_base,
                anchor_plan=anchor_plan,
                followup_plan=smol_followup,
                enforce_gate_a=False,
            )
            del runner
            torch.cuda.empty_cache()

    print("\n=== P84 W2-02 DS-FG PILOT COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
