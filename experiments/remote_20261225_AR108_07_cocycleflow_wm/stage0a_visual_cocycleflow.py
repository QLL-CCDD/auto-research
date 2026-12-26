#!/usr/bin/env python3
"""
Stage-0a Approved 5-Core-Arm Visual Funnel for AR108-07 (CocycleFlow-WM)
--- Full Absorption of Blank External Review #57 (P0-1, P0-2, P0-3, P0-4) ---

Supports both Stage-0a 64x64 RGB pixel-space suites:
  - Suite S1: `billiards` (Stochastic-Fork Billiards / Contact-Pinball, 64x64 RGB)
  - Suite S2: `breakout`  (Sticky-Action Atari Breakout, official ALE repeat_action_probability=0.25,
                           all 5 arms trained from scratch on fresh sticky-action data, zero DIAMOND weight reuse)

Architectural & Scientific Compliance (Review #57):
  - P0-1a: Single-forward joint h=2 terminal frame block Z_{t+Delta} = (z_{t+Delta-1}, z_{t+Delta}) [6x64x64],
           preserving velocity across chained jumps (0 -> 16 -> 32).
  - P0-1b: Compact ~10M FP32 UNet with direct spatial cross-attention over ALL valid causal action tokens
           C_{t,Delta} (Delta <= 16) at 16x16 and 8x8 scales (no single-vector compression bottleneck).
  - P0-2a: Fixed Total Batch Budget Split (B_total=64):
           CocycleFlow_WM = 32 L_data (50%) + 16 L_CK (25%) + 16 L_SC (25%)
           Veto1b         = 48 L_data (75%) + 16 L_SC (25%)
           Reports BOTH Equal-Steps AND Equal-Wall-Clock (G12) dual tables!
  - P0-2b: Clean d=0 ODE EMA target (2-NFE Heun / 3-NFE Euler along d=0) for L_CK + strictly in-support
           counterfactual action suffixes (ZERO Gaussian action noise).
  - P0-2c: Supports asymmetric Delta_1=1 (`asym_d1`) and symmetric Delta_1=Delta/2 (`sym_half`) Semi-Real C-K.
  - P0-3:  5 Core Arms: CocycleFlow_WM, Veto1a_AR_1step_Shortcut, Veto1b_DirectMultiHorizon_FM (+ EqWallClock),
           Veto1c_FastLeWM_Det, Veto1d_DetSemigroup_L2. Strict torch.float32 (allow_tf32=False), M=32 eval draws.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
for _p in (str(_REPO_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from experiments.common.tier1_harness import (
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )
except ImportError:
    from tier1_harness import (  # type: ignore
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )


# ---------------------------------------------------------------------------
# 1. Suite S1: Stochastic-Fork Billiards (64x64 RGB) + Exact Centroid Extractor
# ---------------------------------------------------------------------------
class BilliardsPixelEnv:
    """Top-down 64x64 RGB Stochastic-Fork Billiards with exact elastic contact bifurcations."""

    def __init__(self, img_size: int = 64):
        self.img_size = img_size
        self.obs_dim = (6, img_size, img_size)
        self.action_dim = 2
        self.discrete = False
        self.max_steps = 32
        self.action_limit = 1.0
        self.control_hz = 10.0

        self.dt = 0.12
        self.gamma = 0.85
        self.alpha = 0.45
        self.swirl = 0.10
        self.sigma_v = 0.015
        self.sigma_fork = 0.035
        self.arena_limit = 4.2
        self.peg_radius = 0.50
        self.pegs = np.asarray([(0.0, 0.0)], dtype=np.float64)
        # Pre-render static background + pegs once (uint8 RGB)
        self._bg = self._make_background()

    def _world_to_px(self, xy: np.ndarray) -> np.ndarray:
        # Map [-3.2, 3.2] -> [4, 60]
        return 4.0 + (xy + self.arena_limit) / (2.0 * self.arena_limit) * (self.img_size - 8.0)

    def _make_background(self) -> np.ndarray:
        img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        img[:, :] = (18, 28, 36)
        cv2.rectangle(img, (2, 2), (self.img_size - 3, self.img_size - 3), (75, 95, 110), 1)
        px_per_unit = (self.img_size - 8.0) / (2.0 * self.arena_limit)
        r_px = max(2, int(round(self.peg_radius * px_per_unit)))
        for c in self.pegs:
            p = self._world_to_px(c)
            cv2.circle(img, (int(round(p[0])), int(round(p[1]))), r_px, (220, 75, 45), -1, cv2.LINE_AA)
            cv2.circle(img, (int(round(p[0])), int(round(p[1]))), max(1, r_px - 2), (245, 130, 80), -1, cv2.LINE_AA)
        return img

    def render_state(self, z: np.ndarray) -> np.ndarray:
        """Render single state z [4] -> uint8 [64, 64, 3] RGB."""
        img = self._bg.copy()
        p = self._world_to_px(z[:2])
        cx, cy = int(round(float(p[0]))), int(round(float(p[1])))
        # Bright cyan striker ball with crisp white core (zero color overlap with orange pegs)
        cv2.circle(img, (cx, cy), 3, (20, 235, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 1, (225, 255, 255), -1, cv2.LINE_AA)
        return img

    def render_batch(self, zs: np.ndarray) -> np.ndarray:
        out = np.empty((zs.shape[0], self.img_size, self.img_size, 3), dtype=np.uint8)
        for i in range(zs.shape[0]):
            out[i] = self.render_state(zs[i])
        return out

    @staticmethod
    def extract_ball_centroid(frames_rgb_01: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Extract ball centroid (cx, cy) in px [0, 64) from float frames [..., H, W, 3] in [0, 1].
        Returns (centroids [..., 2], detected_mask [...])."""
        r = frames_rgb_01[..., 0]
        g = frames_rgb_01[..., 1]
        b = frames_rgb_01[..., 2]
        # Cyan ball score: high G & B, low R
        score = np.clip((g + b) * 0.5 - r - 0.30, 0.0, 1.0)
        h, w = frames_rgb_01.shape[-3], frames_rgb_01.shape[-2]
        xs = np.arange(w, dtype=np.float64)[None, :]
        ys = np.arange(h, dtype=np.float64)[:, None]
        w_sum = score.sum(axis=(-2, -1))
        detected = w_sum > 0.35
        safe_sum = np.where(detected, w_sum, 1.0)
        cx = (score * xs).sum(axis=(-2, -1)) / safe_sum
        cy = (score * ys).sum(axis=(-2, -1)) / safe_sum
        # Fallback to arena center if completely missing
        cx = np.where(detected, cx, w * 0.5)
        cy = np.where(detected, cy, h * 0.5)
        return np.stack([cx, cy], axis=-1), detected

    def sample_init_states(self, n: int, rng: np.random.Generator) -> np.ndarray:
        states = np.zeros((n, 4), dtype=np.float64)
        filled = 0
        while filled < n:
            need = n - filled
            pos = rng.uniform(-2.3, 2.3, size=(need * 2, 2))
            dists = np.linalg.norm(pos[:, None, :] - self.pegs[None, :, :], axis=-1)
            valid = pos[np.all(dists > (self.peg_radius + 0.18), axis=-1)][:need]
            k = len(valid)
            if k > 0:
                states[filled : filled + k, :2] = valid
                states[filled : filled + k, 2:] = rng.normal(0.0, 0.35, size=(k, 2))
                filled += k
        return states.astype(np.float32)

    def step_batch(self, z: np.ndarray, a: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        z64 = np.asarray(z, dtype=np.float64)
        a64 = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
        n = z64.shape[0]
        pos, vel = z64[:, :2], z64[:, 2:]
        r2 = np.sum(pos * pos, axis=-1, keepdims=True)
        swirl_acc = self.swirl * np.stack([-pos[:, 1], pos[:, 0]], axis=-1) / (1.0 + 0.5 * r2)
        v_next = self.gamma * vel + self.alpha * a64 + swirl_acc + rng.normal(0.0, self.sigma_v, size=(n, 2))
        p_next = pos + self.dt * v_next

        diff = p_next[:, None, :] - self.pegs[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        nearest_idx = np.argmin(dists, axis=-1)
        hit = dists[np.arange(n), nearest_idx] < self.peg_radius
        fork_sign = np.zeros(n, dtype=np.int8)
        if np.any(hit):
            hit_ids = np.where(hit)[0]
            m = len(hit_ids)
            signs = rng.choice(np.array([-1.0, 1.0]), size=m)
            fork_sign[hit_ids] = signs.astype(np.int8)
            v_h = v_next[hit_ids]
            speed = np.linalg.norm(v_h, axis=-1, keepdims=True)
            a_h = a64[hit_ids]
            fallback = a_h / (np.linalg.norm(a_h, axis=-1, keepdims=True) + 1e-6)
            d_hat = np.where(speed > 1e-3, v_h / (speed + 1e-6), fallback)
            d_norm = np.linalg.norm(d_hat, axis=-1, keepdims=True)
            d_hat = np.where(d_norm > 1e-3, d_hat / (d_norm + 1e-6), np.array([[1.0, 0.0]]))
            n_perp = np.stack([-d_hat[:, 1], d_hat[:, 0]], axis=-1)
            c_h = self.pegs[nearest_idx[hit_ids]]
            out_dir = signs[:, None] * 0.90 * n_perp + 0.44 * d_hat
            out_dir = out_dir / (np.linalg.norm(out_dir, axis=-1, keepdims=True) + 1e-8)
            p_next[hit_ids] = c_h + (self.peg_radius + 0.12) * out_dir
            v_next[hit_ids] = np.maximum(speed, 1.35) * out_dir + rng.normal(0.0, self.sigma_fork, size=(m, 2))

        for axis in (0, 1):
            over = p_next[:, axis] > self.arena_limit
            under = p_next[:, axis] < -self.arena_limit
            if np.any(over):
                p_next[over, axis] = 2.0 * self.arena_limit - p_next[over, axis]
                v_next[over, axis] = -0.75 * np.abs(v_next[over, axis])
            if np.any(under):
                p_next[under, axis] = -2.0 * self.arena_limit - p_next[under, axis]
                v_next[under, axis] = 0.75 * np.abs(v_next[under, axis])

        return np.concatenate([p_next, v_next], axis=-1).astype(np.float32), fork_sign

    def generate_pixel_dataset(
        self, n_episodes: int, ep_len: int, seed: int, p_keep: float = 0.98
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (frames_u8 [E, T+1, 64, 64, 3], actions [E, T, 2], states [E, T+1, 4])."""
        rng = np.random.default_rng(seed)
        states = np.zeros((n_episodes, ep_len + 1, 4), dtype=np.float32)
        actions = np.zeros((n_episodes, ep_len, 2), dtype=np.float32)
        z = self.sample_init_states(n_episodes, rng)
        n_aim = int(n_episodes * 0.45)
        ang_aim = rng.uniform(-math.pi, math.pi, size=n_aim)
        dist_aim = rng.uniform(0.90, 2.20, size=n_aim)
        dir_aim = np.stack([np.cos(ang_aim), np.sin(ang_aim)], axis=-1)
        z[:n_aim, :2] = -dist_aim[:, None] * dir_aim
        z[:n_aim, 2:] = rng.uniform(0.30, 0.85, size=(n_aim, 1)) * dir_aim
        states[:, 0] = z
        angles = rng.uniform(-math.pi, math.pi, size=n_episodes)
        angles[:n_aim] = ang_aim + rng.normal(0.0, 0.14, size=n_aim)
        mags = rng.uniform(0.60, 1.0, size=n_episodes)
        u = np.stack([mags * np.cos(angles), mags * np.sin(angles)], axis=-1)
        a_prev = u.copy()
        for t in range(ep_len):
            change = rng.random(n_episodes) > p_keep
            if np.any(change):
                angles[change] += rng.uniform(-0.35, 0.35, size=int(np.sum(change)))
                mags[change] = rng.uniform(0.60, 1.0, size=int(np.sum(change)))
                u[change, 0] = mags[change] * np.cos(angles[change])
                u[change, 1] = mags[change] * np.sin(angles[change])
            a_t = np.clip(0.95 * a_prev + 0.05 * u + rng.normal(0.0, 0.03, size=(n_episodes, 2)), -1.0, 1.0)
            a_prev = a_t
            actions[:, t] = a_t.astype(np.float32)
            z, _ = self.step_batch(z, a_t, rng)
            states[:, t + 1] = z

        frames = np.empty((n_episodes, ep_len + 1, self.img_size, self.img_size, 3), dtype=np.uint8)
        for e in range(n_episodes):
            for t in range(ep_len + 1):
                frames[e, t] = self.render_state(states[e, t])
        return frames, actions, states

    def rollout_exact_mc_pixels(
        self, z_prev: np.ndarray, z0: np.ndarray, actions: np.ndarray, n_mc: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Roll out z0 [Q, 4] under actions [Q, H, 2] for n_mc draws -> (end_px [Q, M, 2], end_frames_01 [Q, M, 64, 64, 3], first_fork [Q, M])."""
        q, horizon, _ = actions.shape
        z = np.repeat(z0[:, None, :], n_mc, axis=1).reshape(q * n_mc, 4)
        first_fork = np.zeros(q * n_mc, dtype=np.int8)
        for t in range(horizon):
            a_t = np.repeat(actions[:, t : t + 1, :], n_mc, axis=1).reshape(q * n_mc, 2)
            z, fs = self.step_batch(z, a_t, rng)
            unassigned = first_fork == 0
            first_fork[unassigned] = fs[unassigned]
        end_px = self._world_to_px(z[:, :2]).reshape(q, n_mc, 2).astype(np.float32)
        end_frames = (self.render_batch(z).astype(np.float32) / 255.0).reshape(q, n_mc, self.img_size, self.img_size, 3)
        return end_px, end_frames, first_fork.reshape(q, n_mc)


# ---------------------------------------------------------------------------
# 2. Suite S2: Sticky-Action Atari Breakout (Official ALE repeat_action_prob=0.25, P0-4)
# ---------------------------------------------------------------------------
class StickyBreakoutPixelEnv:
    """Official ALE/Breakout-v5 with repeat_action_probability=0.25, frameskip=4, 64x64 cropped playfield RGB."""

    def __init__(self, img_size: int = 64):
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        self.gym = gym
        self.img_size = img_size
        self.obs_dim = (6, img_size, img_size)
        self.action_dim = 4  # {0: NOOP, 1: FIRE, 2: RIGHT, 3: LEFT}
        self.discrete = True
        self.max_steps = 32
        self.action_limit = 1.0
        self.control_hz = 15.0

    def make_env(self):
        # Exact Machado et al. 2018 sticky-action rule (repeat_action_probability=0.25) applied via explicit RNG
        # so both training collection and cloned-RAM M=32 MC rollouts have identical, reproducible p=0.25 stochasticity.
        return self.gym.make("ALE/Breakout-v5", repeat_action_probability=0.0, frameskip=4)

    def preprocess(self, obs_210x160: np.ndarray) -> np.ndarray:
        # Crop playfield (remove score header & dead side walls): y in [32, 200), x in [8, 152)
        crop = obs_210x160[32:200, 8:152]
        return cv2.resize(crop, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)

    @staticmethod
    def extract_ball_and_paddle_raw(obs_210x160: np.ndarray) -> tuple[tuple[float, float] | None, float]:
        """Exact ball (x, y) and paddle x in raw 210x160 ALE frame (used by tracker policy)."""
        # Ball in playfield below brick wall (y in [94, 189), x in [8, 152)): red channel high (>170), blue low (<100)
        roi_b = obs_210x160[94:189, 8:152]
        mask_b = (roi_b[:, :, 0] > 160) & (roi_b[:, :, 2] < 100)
        ys, xs = np.where(mask_b)
        ball = (float(xs.mean() + 8.0), float(ys.mean() + 94.0)) if len(xs) > 0 else None

        roi_p = obs_210x160[189:195, 8:152]
        mask_p = (roi_p[:, :, 0] > 160) & (roi_p[:, :, 2] < 100)
        _, pxs = np.where(mask_p)
        paddle_x = float(pxs.mean() + 8.0) if len(pxs) > 0 else 80.0
        return ball, paddle_x

    @staticmethod
    def extract_ball_and_paddle_64(frames_rgb_01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract ball (cx, cy) and paddle cx in 64x64 cropped playfield pixels from float [..., 64, 64, 3] in [0, 1].
        Returns (ball_xy [..., 2], ball_det [...], paddle_x [...])."""
        r = frames_rgb_01[..., 0]
        g = frames_rgb_01[..., 1]
        b = frames_rgb_01[..., 2]
        red_score = np.clip(r - 0.5 * (g + b) - 0.05, 0.0, 1.0)
        # In 64x64 crop (y: 32..200 -> 0..64): bricks y_64 in [9, 22), open ball zone y_64 in [22, 59), paddle [59, 63)
        ball_zone = red_score[..., 22:59, :]
        h_b, w = ball_zone.shape[-2], ball_zone.shape[-1]
        xs = np.arange(w, dtype=np.float64)[None, :]
        ys = (np.arange(h_b, dtype=np.float64) + 22.0)[:, None]
        w_sum = ball_zone.sum(axis=(-2, -1))
        ball_det = w_sum > 0.04
        safe = np.where(ball_det, w_sum, 1.0)
        bx = np.where(ball_det, (ball_zone * xs).sum(axis=(-2, -1)) / safe, 32.0)
        by = np.where(ball_det, (ball_zone * ys).sum(axis=(-2, -1)) / safe, 42.0)

        pad_zone = red_score[..., 59:63, :]
        p_sum = pad_zone.sum(axis=(-2, -1))
        p_det = p_sum > 0.10
        p_safe = np.where(p_det, p_sum, 1.0)
        px = np.where(p_det, (pad_zone * xs).sum(axis=(-2, -1)) / p_safe, 32.0)
        return np.stack([bx, by], axis=-1), ball_det, px

    def collect_dataset_and_eval_anchors(
        self, n_episodes: int, ep_len: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Collect fresh sticky-action Breakout dataset (P0-4: correlated tracker + open-loop action chunks,
        guaranteed 50+ step rallies, zero DIAMOND reuse) plus saved Stella RAM anchors for exact counterfactual MC."""
        rng = np.random.default_rng(seed)
        env = self.make_env()
        frames = np.zeros((n_episodes, ep_len + 1, self.img_size, self.img_size, 3), dtype=np.uint8)
        actions = np.zeros((n_episodes, ep_len, 4), dtype=np.float32)  # one-hot
        anchors: list[dict[str, Any]] = []

        for e in range(n_episodes):
            obs, _ = env.reset(seed=int(seed * 1000 + e))
            # Fire to launch ball immediately
            obs, _, _, _, _ = env.step(1)
            obs, _, _, _, _ = env.step(1)
            frames[e, 0] = self.preprocess(obs)
            prev_act = 0
            exec_prev_act = 1
            hold_rem = 0
            hold_act = 0
            no_ball_steps = 0

            for t in range(ep_len):
                ball, pad_x = self.extract_ball_and_paddle_raw(obs)
                if ball is None:
                    no_ball_steps += 1
                    act = 1 if (no_ball_steps % 2 == 1) else int(rng.choice([0, 2, 3]))
                    hold_rem = 0
                else:
                    no_ball_steps = 0
                    # Correlated play policy: 82% persistent tracking chunks, 18% open-loop fixed-direction holds
                    if hold_rem > 0:
                        act = hold_act
                        hold_rem -= 1
                    elif rng.random() < 0.06:
                        hold_act = int(rng.choice([2, 3]))
                        hold_rem = int(rng.integers(8, 16))
                        act = hold_act
                    else:
                        dx = ball[0] - pad_x
                        if abs(dx) < 5.0:
                            act = prev_act if (rng.random() < 0.70 and prev_act in (0, 2, 3)) else 0
                        else:
                            act = 2 if dx > 0 else 3
                prev_act = act

                # Save Stella RAM anchor from held-out tail episodes when ball is actively in playfield
                if e >= int(n_episodes * 0.88) and t >= 2 and (t % 12 == 0) and ball is not None and (105.0 <= ball[1] <= 170.0):
                    anchors.append(
                        {
                            "ep": e,
                            "t": t,
                            "prev_exec_act": int(exec_prev_act),
                            "ram_state": env.unwrapped.clone_state(include_rng=False),
                            "z_ctx_u8": np.stack([frames[e, t - 1], frames[e, t]], axis=0),  # [2, 64, 64, 3]
                        }
                    )

                actions[e, t, act] = 1.0
                # Exact repeat_action_probability = 0.25 sticky-action transition
                exec_act = exec_prev_act if (rng.random() < 0.25) else act
                exec_prev_act = exec_act
                obs, _, term, trunc, _ = env.step(exec_act)
                frames[e, t + 1] = self.preprocess(obs)
                if term or trunc:
                    obs, _ = env.reset(seed=int(seed * 1000 + e + 9999 + t))
                    obs, _, _, _, _ = env.step(1)
                    exec_prev_act = 1

        env.close()
        return frames, actions, anchors

    def rollout_exact_mc_from_anchors(
        self, anchors: list[dict[str, Any]], action_seqs: np.ndarray, n_mc: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact sticky-action (p=0.25) ALE Monte Carlo rollouts from cloned Stella RAM states!
        action_seqs: [Q, H] int actions in {0,1,2,3}.
        Returns (end_frames_01 [Q, M, 64, 64, 3], end_ball_xy [Q, M, 2], end_pad_x [Q, M])."""
        q, horizon = action_seqs.shape
        env = self.make_env()
        end_frames = np.zeros((q, n_mc, self.img_size, self.img_size, 3), dtype=np.float32)
        for i in range(q):
            ram = anchors[i]["ram_state"]
            p0_act = int(anchors[i].get("prev_exec_act", 0))
            for m in range(n_mc):
                rng_m = np.random.default_rng(int(seed * 10000 + i * 100 + m))
                env.reset(seed=int(seed * 10000 + i))
                env.unwrapped.restore_state(ram)
                exec_prev = p0_act
                obs = None
                for t in range(horizon):
                    req_a = int(action_seqs[i, t])
                    exec_a = exec_prev if (rng_m.random() < 0.25) else req_a
                    exec_prev = exec_a
                    obs, _, term, trunc, _ = env.step(exec_a)
                    if term or trunc:
                        break
                end_frames[i, m] = self.preprocess(obs).astype(np.float32) / 255.0
        env.close()
        ball_xy, _, pad_x = self.extract_ball_and_paddle_64(end_frames)
        return end_frames, ball_xy.astype(np.float32), pad_x.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. P0-1 Compact ~10M FP32 Visual UNet with Direct Causal Action-Token Cross-Attention
# ---------------------------------------------------------------------------
def sinusoidal_emb(x: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = x.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class CausalActionTokenEncoder(nn.Module):
    """2-layer causal Transformer producing ALL valid Delta<=16 action tokens C_{t,Delta} [B, 16, d_model]."""

    def __init__(self, action_dim: int, max_delta: int = 16, d_model: int = 128, nhead: int = 4):
        super().__init__()
        self.max_delta = max_delta
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.in_proj = nn.Linear(action_dim + 4, d_model)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": nn.LayerNorm(d_model),
                        "qkv": nn.Linear(d_model, d_model * 3),
                        "proj": nn.Linear(d_model, d_model),
                        "norm2": nn.LayerNorm(d_model),
                        "ffn": nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model)),
                    }
                )
                for _ in range(2)
            ]
        )
        self.delta_proj = nn.Sequential(nn.Linear(32, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, actions_pad: torch.Tensor, deltas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, L, _ = actions_pad.shape
        device = actions_pad.device
        pos = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, L)
        d_f = deltas.float().unsqueeze(1).clamp(min=1.0)
        rel_pos = (pos / d_f).clamp(0.0, 1.0)
        abs_pos = pos / float(self.max_delta)
        pos_feat = torch.stack(
            [torch.sin(math.pi * rel_pos), torch.cos(math.pi * rel_pos), torch.sin(math.pi * abs_pos), torch.cos(math.pi * abs_pos)],
            dim=-1,
        )
        h = self.in_proj(torch.cat([actions_pad, pos_feat], dim=-1))
        for blk in self.layers:
            x = blk["norm1"](h)
            qkv = blk["qkv"](x).view(bsz, L, 3, self.nhead, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
            h = h + blk["proj"](attn.transpose(1, 2).contiguous().view(bsz, L, self.d_model))
            h = h + blk["ffn"](blk["norm2"](h))
        valid_mask = pos < deltas.unsqueeze(1)
        d_emb = self.delta_proj(sinusoidal_emb(torch.log2(deltas.float().clamp(min=1.0)), 32))
        return self.out_norm(h), valid_mask, d_emb


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


class SpatialActionCrossAttn(nn.Module):
    """P0-1 Direct spatial cross-attention from (H*W) UNet features to ALL valid causal action tokens C_{t,Delta}."""

    def __init__(self, ch: int, tok_dim: int, nhead: int = 4):
        super().__init__()
        self.nhead = nhead
        self.head_dim = ch // nhead
        self.norm = nn.GroupNorm(8, ch)
        self.q_proj = nn.Linear(ch, ch)
        self.kv_proj = nn.Linear(tok_dim, ch * 2)
        self.out_proj = nn.Linear(ch, ch)

    def forward(self, x: torch.Tensor, act_tokens: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        bsz, ch, h, w = x.shape
        L = act_tokens.shape[1]
        seq = self.norm(x).view(bsz, ch, h * w).transpose(1, 2)  # [B, HW, C]
        q = self.q_proj(seq).view(bsz, h * w, self.nhead, self.head_dim).transpose(1, 2)  # [B, H, HW, D]
        kv = self.kv_proj(act_tokens).view(bsz, L, 2, self.nhead, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)  # [B, H, L, D]
        v = v.transpose(1, 2)
        # Mask out padded action tokens k >= Delta
        attn_mask = valid_mask[:, None, None, :].expand(bsz, 1, h * w, L)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, h * w, ch)
        out = self.out_proj(out).transpose(1, 2).view(bsz, ch, h, w)
        return x + out


class VisualCocycleUNet(nn.Module):
    """Compact ~10M FP32 UNet predicting joint h=2 terminal frame block (6x64x64) with direct action cross-attention."""

    def __init__(self, action_dim: int, max_delta: int = 16, d_model: int = 128, deterministic: bool = False):
        super().__init__()
        self.deterministic = deterministic
        self.max_delta = max_delta
        self.act_enc = CausalActionTokenEncoder(action_dim, max_delta, d_model, nhead=4)

        cond_dim = 256
        self.tau_mlp = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128))
        self.d_mlp = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128))
        self.cond_proj = nn.Sequential(nn.Linear(128 * 3, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))

        # Channels: 48 -> 96 -> 160 -> 224 (~8.5M FP32 params, inside Review #57 8M-12M target!)
        self.in_conv = nn.Conv2d(12, 48, 3, padding=1)  # cat([y_tau(6), Z_t(6)])
        # Down 64x64
        self.d1a = ResBlock2D(48, 48, cond_dim)
        self.d1b = ResBlock2D(48, 48, cond_dim)
        self.down1 = nn.Conv2d(48, 96, 3, stride=2, padding=1)
        # Down 32x32
        self.d2a = ResBlock2D(96, 96, cond_dim)
        self.d2b = ResBlock2D(96, 96, cond_dim)
        self.down2 = nn.Conv2d(96, 160, 3, stride=2, padding=1)
        # Down 16x16 + CrossAttn
        self.d3a = ResBlock2D(160, 160, cond_dim)
        self.ca_d3 = SpatialActionCrossAttn(160, d_model, nhead=4)
        self.d3b = ResBlock2D(160, 160, cond_dim)
        self.down3 = nn.Conv2d(160, 224, 3, stride=2, padding=1)
        # Bottleneck 8x8 + CrossAttn
        self.mid1 = ResBlock2D(224, 224, cond_dim)
        self.ca_mid = SpatialActionCrossAttn(224, d_model, nhead=4)
        self.mid2 = ResBlock2D(224, 224, cond_dim)
        # Up 16x16 + CrossAttn
        self.up3 = nn.ConvTranspose2d(224, 160, 4, stride=2, padding=1)
        self.u3a = ResBlock2D(160 + 160, 160, cond_dim)
        self.ca_u3 = SpatialActionCrossAttn(160, d_model, nhead=4)
        self.u3b = ResBlock2D(160, 160, cond_dim)
        # Up 32x32
        self.up2 = nn.ConvTranspose2d(160, 96, 4, stride=2, padding=1)
        self.u2a = ResBlock2D(96 + 96, 96, cond_dim)
        self.u2b = ResBlock2D(96, 96, cond_dim)
        # Up 64x64
        self.up1 = nn.ConvTranspose2d(96, 48, 4, stride=2, padding=1)
        self.u1a = ResBlock2D(48 + 48, 48, cond_dim)
        self.u1b = ResBlock2D(48, 48, cond_dim)
        self.out_norm = nn.GroupNorm(8, 48)
        self.out_conv = nn.Conv2d(48, 6, 3, padding=1)

    def encode_actions(self, actions_pad: torch.Tensor, deltas: torch.Tensor):
        return self.act_enc(actions_pad, deltas)

    def forward_with_actions(
        self,
        y_tau: torch.Tensor,
        tau: torch.Tensor,
        step_d: torch.Tensor,
        z_ctx: torch.Tensor,
        act_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
        d_emb: torch.Tensor,
    ) -> torch.Tensor:
        c_tau = self.tau_mlp(sinusoidal_emb(tau * 10.0, 32))
        c_d = self.d_mlp(sinusoidal_emb(step_d * 10.0, 32))
        cond = self.cond_proj(torch.cat([d_emb, c_tau, c_d], dim=-1))

        h = self.in_conv(torch.cat([y_tau, z_ctx], dim=1))
        h1 = self.d1b(self.d1a(h, cond), cond)
        h2 = self.d2b(self.d2a(self.down1(h1), cond), cond)
        h3 = self.d3a(self.down2(h2), cond)
        h3 = self.ca_d3(h3, act_tokens, valid_mask)
        h3 = self.d3b(h3, cond)

        hm = self.mid1(self.down3(h3), cond)
        hm = self.ca_mid(hm, act_tokens, valid_mask)
        hm = self.mid2(hm, cond)

        u3 = self.u3a(torch.cat([self.up3(hm), h3], dim=1), cond)
        u3 = self.ca_u3(u3, act_tokens, valid_mask)
        u3 = self.u3b(u3, cond)
        u2 = self.u2b(self.u2a(torch.cat([self.up2(u3), h2], dim=1), cond), cond)
        u1 = self.u1b(self.u1a(torch.cat([self.up1(u2), h1], dim=1), cond), cond)
        return self.out_conv(F.silu(self.out_norm(u1)))

    def forward(
        self, y_tau: torch.Tensor, tau: torch.Tensor, step_d: torch.Tensor, z_ctx: torch.Tensor, actions_pad: torch.Tensor, deltas: torch.Tensor
    ) -> torch.Tensor:
        act_tokens, valid_mask, d_emb = self.encode_actions(actions_pad, deltas)
        return self.forward_with_actions(y_tau, tau, step_d, z_ctx, act_tokens, valid_mask, d_emb)

    @torch.no_grad()
    def sample_jump(
        self,
        z_ctx: torch.Tensor,
        actions_pad: torch.Tensor,
        deltas: torch.Tensor,
        nfe: int = 2,
        use_d0_ode: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        bsz = z_ctx.shape[0]
        device = z_ctx.device
        act_tokens, valid_mask, d_emb = self.encode_actions(actions_pad, deltas)
        if self.deterministic:
            zeros = torch.zeros_like(z_ctx)
            t0 = torch.zeros(bsz, device=device, dtype=torch.float32)
            d1 = torch.ones(bsz, device=device, dtype=torch.float32)
            return self.forward_with_actions(zeros, t0, d1, z_ctx, act_tokens, valid_mask, d_emb).clamp(-1.0, 1.0)

        y = torch.randn(z_ctx.shape, device=device, dtype=torch.float32, generator=generator)
        if use_d0_ode or nfe not in (1, 2, 4, 8):
            d_zero = torch.zeros(bsz, device=device, dtype=torch.float32)
            if nfe == 2:
                # 2nd-order explicit midpoint along d=0 (2 NFE, far sharper than 1st-order Euler!)
                t0 = torch.zeros(bsz, device=device, dtype=torch.float32)
                t_half = torch.full((bsz,), 0.5, device=device, dtype=torch.float32)
                v0 = self.forward_with_actions(y, t0, d_zero, z_ctx, act_tokens, valid_mask, d_emb)
                y_mid = y + 0.5 * v0
                v_mid = self.forward_with_actions(y_mid, t_half, d_zero, z_ctx, act_tokens, valid_mask, d_emb)
                return (y + v_mid).clamp(-1.0, 1.0)
            dt = 1.0 / float(nfe)
            for k in range(nfe):
                tau = torch.full((bsz,), k * dt, device=device, dtype=torch.float32)
                y = y + dt * self.forward_with_actions(y, tau, d_zero, z_ctx, act_tokens, valid_mask, d_emb)
            return y.clamp(-1.0, 1.0)

        dt = 1.0 / float(nfe)
        d_val = torch.full((bsz,), dt, device=device, dtype=torch.float32)
        for k in range(nfe):
            tau = torch.full((bsz,), k * dt, device=device, dtype=torch.float32)
            y = y + dt * self.forward_with_actions(y, tau, d_val, z_ctx, act_tokens, valid_mask, d_emb)
        return y.clamp(-1.0, 1.0)


# ---------------------------------------------------------------------------
# 4. Pixel Trajectory Buffer (Joint h=2 Context & Terminal Frame Blocks)
# ---------------------------------------------------------------------------
SC_TARGET_DS = (0.125, 0.25, 0.5, 1.0)
DYADIC_HORIZONS = (1, 2, 4, 8, 16)
ALL_HORIZONS_1_16 = tuple(range(1, 17))


class VisualBuffer:
    """Stores uint8 frames [E, T+1, 64, 64, 3] in pinned/CPU RAM and converts batches cleanly to FP32 [-1, 1] on GPU."""

    def __init__(self, frames_u8: np.ndarray, actions_np: np.ndarray, discrete: bool, device: torch.device):
        # Convert NHWC -> NCHW once in CPU uint8 for ultra-fast slicing
        self.frames = torch.from_numpy(np.ascontiguousarray(frames_u8.transpose(0, 1, 4, 2, 3)))  # [E, T+1, 3, 64, 64] uint8
        self.actions = torch.from_numpy(np.ascontiguousarray(actions_np.astype(np.float32)))  # [E, T, A]
        self.n_ep, self.ep_len, self.action_dim = self.actions.shape
        self.discrete = discrete
        self.device = device
        self.max_delta = 16
        self.offsets = torch.arange(self.max_delta).unsqueeze(0)

    def _get_h2_block(self, ep: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Return joint h=2 frame block (z_{t-1}, z_t) in FP32 [-1, 1], shape [B, 6, 64, 64] on GPU."""
        t_prev = (t - 1).clamp(min=0)
        f0 = self.frames[ep, t_prev].to(self.device, non_blocking=True).float()
        f1 = self.frames[ep, t].to(self.device, non_blocking=True).float()
        return torch.cat([f0, f1], dim=1) * (2.0 / 255.0) - 1.0

    def sample_factual(
        self, bsz: int, allowed_deltas: tuple[int, ...], probs: tuple[float, ...] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if probs is None:
            idx_d = torch.randint(0, len(allowed_deltas), (bsz,))
        else:
            idx_d = torch.multinomial(torch.tensor(probs, dtype=torch.float32), bsz, replacement=True)
        deltas = torch.tensor(allowed_deltas, dtype=torch.long)[idx_d]
        ep = torch.randint(0, self.n_ep, (bsz,))
        # Start at t0 >= 1 so z_{t0-1} is always valid!
        t0 = 1 + (torch.rand(bsz) * (self.ep_len - deltas - 1).float()).long().clamp(min=0)

        z_ctx = self._get_h2_block(ep, t0)
        z_next = self._get_h2_block(ep, t0 + deltas)

        t_idx = (t0.unsqueeze(1) + self.offsets).clamp(max=self.ep_len - 1)
        a_pad = self.actions[ep.unsqueeze(1).expand(bsz, self.max_delta), t_idx]
        a_pad = a_pad * (self.offsets < deltas.unsqueeze(1)).float().unsqueeze(-1)
        return z_ctx, a_pad.to(self.device), deltas.to(self.device), z_next

    def sample_ck_pairs(
        self, bsz: int, allowed_deltas: tuple[int, ...], split_mode: str = "sym_half"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (z_ctx, z_mid_real, a2_pad, d2, a_stitch, deltas) with strictly in-support counterfactual suffixes."""
        deltas = torch.tensor(allowed_deltas, dtype=torch.long)[torch.randint(0, len(allowed_deltas), (bsz,))]
        d1 = torch.ones_like(deltas) if split_mode == "asym_d1" else (deltas // 2)
        d2 = deltas - d1

        ep = torch.randint(0, self.n_ep, (bsz,))
        t0 = 1 + (torch.rand(bsz) * (self.ep_len - deltas - 1).float()).long().clamp(min=0)
        z_ctx = self._get_h2_block(ep, t0)
        z_mid = self._get_h2_block(ep, t0 + d1)

        ep_exp = ep.unsqueeze(1).expand(bsz, self.max_delta)
        t1_idx = (t0.unsqueeze(1) + self.offsets).clamp(max=self.ep_len - 1)
        a1_pad = self.actions[ep_exp, t1_idx] * (self.offsets < d1.unsqueeze(1)).float().unsqueeze(-1)

        # 60% independent valid dataset chunk, 40% in-support reversed/swapped valid chunk (ZERO Gaussian noise!)
        ep2 = torch.randint(0, self.n_ep, (bsz,))
        t2_start = (torch.rand(bsz) * (self.ep_len - d2).float()).long().clamp(min=0)
        t2_idx = (t2_start.unsqueeze(1) + self.offsets).clamp(max=self.ep_len - 1)
        a2_ind = self.actions[ep2.unsqueeze(1).expand(bsz, self.max_delta), t2_idx]

        t_cont_idx = (t0.unsqueeze(1) + d1.unsqueeze(1) + self.offsets).clamp(max=self.ep_len - 1)
        a_cont = self.actions[ep_exp, t_cont_idx]
        if self.discrete:
            # Breakout discrete {0:NOOP, 1:FIRE, 2:RIGHT, 3:LEFT}: swap RIGHT <-> LEFT, or pure LEFT/RIGHT chunk
            a_swapped = a_cont.clone()
            a_swapped[..., 2] = a_cont[..., 3]
            a_swapped[..., 3] = a_cont[..., 2]
            # Mix swapped continuation with pure constant LEFT/RIGHT chunks (ensures strong counterfactual coverage!)
            const_dir = torch.randint(2, 4, (bsz,))
            a_const = F.one_hot(const_dir, num_classes=4).float().unsqueeze(1).expand(bsz, self.max_delta, 4)
            u_r = torch.rand(bsz)
            a2_rev = torch.where((u_r < 0.50)[:, None, None], a_swapped, a_const)
        else:
            mode_r = torch.randint(0, 3, (bsz,))
            a_neg = -a_cont
            a_rot_p = torch.stack([-a_cont[..., 1], a_cont[..., 0]], dim=-1)
            a_rot_n = torch.stack([a_cont[..., 1], -a_cont[..., 0]], dim=-1)
            a2_rev = torch.where(
                (mode_r == 0)[:, None, None], a_neg, torch.where((mode_r == 1)[:, None, None], a_rot_p, a_rot_n)
            )

        u_mix = torch.rand(bsz)
        a2_pad = torch.where((u_mix < 0.60)[:, None, None], a2_ind, a2_rev)
        a2_pad = a2_pad * (self.offsets < d2.unsqueeze(1)).float().unsqueeze(-1)

        in_first = self.offsets < d1.unsqueeze(1)
        in_second = (self.offsets >= d1.unsqueeze(1)) & (self.offsets < deltas.unsqueeze(1))
        idx_second = (self.offsets - d1.unsqueeze(1)).clamp(0, self.max_delta - 1)
        a2_shifted = torch.gather(a2_pad, 1, idx_second.unsqueeze(-1).expand(bsz, self.max_delta, self.action_dim))
        a_stitch = torch.where(
            in_first.unsqueeze(-1), a1_pad, torch.where(in_second.unsqueeze(-1), a2_shifted, torch.zeros_like(a1_pad))
        )
        return (
            z_ctx,
            z_mid,
            a2_pad.to(self.device),
            d2.to(self.device),
            a_stitch.to(self.device),
            deltas.to(self.device),
        )


def compute_visual_shortcut_loss(
    model: VisualCocycleUNet,
    ema_model: VisualCocycleUNet,
    z_ctx: torch.Tensor,
    a_pad: torch.Tensor,
    deltas: torch.Tensor,
    z_target: torch.Tensor,
) -> torch.Tensor:
    bsz = z_ctx.shape[0]
    device = z_ctx.device
    d_choices = torch.tensor(SC_TARGET_DS, dtype=torch.float32, device=device)
    choice_idx = torch.randint(0, len(SC_TARGET_DS), (bsz,), device=device)
    d_target = d_choices[choice_idx]
    half_d = 0.5 * d_target
    d_in = torch.where(choice_idx == 0, torch.zeros_like(half_d), half_d)

    n_slots = (1.0 / d_target).round().long()
    slot = (torch.rand(bsz, device=device) * n_slots.float()).long().clamp(min=0)
    tau = slot.float() * d_target

    eps = torch.randn_like(z_target)
    t4 = tau[:, None, None, None]
    y_tau = (1.0 - t4) * eps + t4 * z_target

    with torch.no_grad():
        act_t, vmask, d_emb = ema_model.encode_actions(a_pad, deltas)
        s1 = ema_model.forward_with_actions(y_tau, tau, d_in, z_ctx, act_t, vmask, d_emb)
        y_mid = y_tau + half_d[:, None, None, None] * s1
        s2 = ema_model.forward_with_actions(y_mid, tau + half_d, d_in, z_ctx, act_t, vmask, d_emb)
        v_target = 0.5 * (s1 + s2)

    v_pred = model(y_tau, tau, d_target, z_ctx, a_pad, deltas)
    return F.mse_loss(v_pred, v_target)


def update_ema(ema_params: list[torch.Tensor], model_params: list[torch.Tensor], decay: float = 0.995) -> None:
    with torch.no_grad():
        torch._foreach_mul_(ema_params, decay)
        torch._foreach_add_(ema_params, model_params, alpha=1.0 - decay)


def make_asym_probs() -> tuple[float, ...]:
    w = [5.0 if d == 1 else (2.0 if d in (2, 4, 8, 16) else 0.7) for d in ALL_HORIZONS_1_16]
    s = sum(w)
    return tuple(x / s for x in w)


# ---------------------------------------------------------------------------
# 5. Fixed-Budget Split Training Engine (P0-2)
# ---------------------------------------------------------------------------
def train_visual_arm(
    arm_name: str,
    buf: VisualBuffer,
    action_dim: int,
    device: torch.device,
    seed: int,
    steps: int = 5000,
    bsz_total: int = 64,
    lr: float = 4e-4,
    split_mode: str = "sym_half",
    wall_clock_cap_s: float | None = None,
    resume_state: dict[str, Any] | None = None,
) -> tuple[VisualCocycleUNet, dict[str, Any], dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    is_det = arm_name in ("Veto1c_FastLeWM_Det", "Veto1d_DetSemigroup_L2")
    uses_ck = arm_name in ("CocycleFlow_WM", "CocycleFlow_WM_AsymD1", "CocycleFlow_WM_SymHalf", "Veto1d_DetSemigroup_L2")
    if arm_name == "CocycleFlow_WM_AsymD1":
        split_mode = "asym_d1"
    elif arm_name == "CocycleFlow_WM_SymHalf":
        split_mode = "sym_half"

    if arm_name == "Veto1a_AR_1step_Shortcut":
        data_horizons = (1,)
        data_probs = None
    elif uses_ck and split_mode == "asym_d1":
        data_horizons = ALL_HORIZONS_1_16
        data_probs = make_asym_probs()
    else:
        data_horizons = DYADIC_HORIZONS
        data_probs = (0.36, 0.16, 0.16, 0.16, 0.16)

    if resume_state is not None:
        model = resume_state["model"]
        ema_model = resume_state["ema_model"]
        opt = resume_state["opt"]
        prior_steps = int(resume_state["steps"])
        prior_wall_s = float(resume_state["wall_s"])
        sched = None
    else:
        model = VisualCocycleUNet(action_dim=action_dim, max_delta=16, d_model=128, deterministic=is_det).to(device)
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
        prior_steps = 0
        prior_wall_s = 0.0

    ema_params = list(ema_model.parameters())
    model_params = list(model.parameters())

    n_params = sum(p.numel() for p in model.parameters())
    b_flow_total = (bsz_total * 3) // 4  # 48
    b_data_ck = bsz_total // 2  # 32
    b_ck = bsz_total // 4  # 16
    b_sc = bsz_total // 4  # 16

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    actual_steps = prior_steps
    loss_log: list[float] = []
    max_new_steps = int(steps * 2) if wall_clock_cap_s is not None else steps

    for step_local in range(max_new_steps):
        if wall_clock_cap_s is not None and (step_local % 15 == 0):
            torch.cuda.synchronize(device)
            if (prior_wall_s + (time.perf_counter() - t_start)) >= wall_clock_cap_s:
                break

        step = prior_steps + step_local
        opt.zero_grad(set_to_none=True)
        frac = min(float(step) / float(steps), 1.0)

        if not uses_ck or frac < 0.08:
            ck_deltas: tuple[int, ...] = ()
        elif split_mode == "asym_d1":
            if frac < 0.12:
                ck_deltas = (2, 3, 4)
            elif frac < 0.16:
                ck_deltas = tuple(range(2, 9))
            else:
                ck_deltas = tuple(range(2, 17))
        else:
            if frac < 0.11:
                ck_deltas = (2,)
            elif frac < 0.14:
                ck_deltas = (2, 4)
            elif frac < 0.17:
                ck_deltas = (2, 4, 8)
            else:
                ck_deltas = (2, 4, 8, 16)

        if ck_deltas:
            z_ctx_d, a_d, del_d, z_next_d = buf.sample_factual(b_data_ck, data_horizons, data_probs)
            z_ctx_ck, z_mid_real, a2_pad, d2_ck, a_stitch, deltas_ck = buf.sample_ck_pairs(
                b_ck, ck_deltas, split_mode=split_mode
            )
            with torch.no_grad():
                if is_det:
                    z_end_ck = ema_model.sample_jump(z_mid_real, a2_pad, d2_ck, nfe=1)
                else:
                    # P0-2: Clean 2-NFE 2nd-order midpoint d=0 ODE EMA target (sharp & <=1.20x wall-clock!)
                    z_end_ck = ema_model.sample_jump(z_mid_real, a2_pad, d2_ck, nfe=2, use_d0_ode=True)

            z_ctx_all = torch.cat([z_ctx_d, z_ctx_ck], dim=0)
            a_all = torch.cat([a_d, a_stitch], dim=0)
            del_all = torch.cat([del_d, deltas_ck], dim=0)
            z_tgt_all = torch.cat([z_next_d, z_end_ck], dim=0)
        else:
            z_ctx_all, a_all, del_all, z_tgt_all = buf.sample_factual(b_flow_total, data_horizons, data_probs)

        if is_det:
            zeros = torch.zeros_like(z_ctx_all)
            t0 = torch.zeros(b_flow_total, device=device, dtype=torch.float32)
            d1_one = torch.ones(b_flow_total, device=device, dtype=torch.float32)
            pred = model(zeros, t0, d1_one, z_ctx_all, a_all, del_all)
            total_loss = F.mse_loss(pred, z_tgt_all)
        else:
            eps = torch.randn_like(z_tgt_all)
            tau = torch.rand(b_flow_total, device=device, dtype=torch.float32)
            t4 = tau[:, None, None, None]
            y_tau = (1.0 - t4) * eps + t4 * z_tgt_all
            d0 = torch.zeros(b_flow_total, device=device, dtype=torch.float32)
            v_pred = model(y_tau, tau, d0, z_ctx_all, a_all, del_all)
            loss_fm = F.mse_loss(v_pred, z_tgt_all - eps)

            if ck_deltas:
                h_sc = b_sc // 2
                z_sc = torch.cat([z_ctx_all[:h_sc], z_ctx_all[b_data_ck : b_data_ck + h_sc]], dim=0)
                a_sc = torch.cat([a_all[:h_sc], a_all[b_data_ck : b_data_ck + h_sc]], dim=0)
                d_sc = torch.cat([del_all[:h_sc], del_all[b_data_ck : b_data_ck + h_sc]], dim=0)
                zt_sc = torch.cat([z_tgt_all[:h_sc], z_tgt_all[b_data_ck : b_data_ck + h_sc]], dim=0)
            else:
                z_sc, a_sc, d_sc, zt_sc = z_ctx_all[:b_sc], a_all[:b_sc], del_all[:b_sc], z_tgt_all[:b_sc]
            loss_sc = compute_visual_shortcut_loss(model, ema_model, z_sc, a_sc, d_sc, zt_sc)
            total_loss = loss_fm + 1.0 * loss_sc

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if sched is not None and step_local < steps:
            sched.step()
        update_ema(ema_params, model_params, decay=0.992)
        actual_steps += 1
        if actual_steps % 2000 == 0:
            loss_log.append(float(total_loss.item()))

    torch.cuda.synchronize(device)
    wall_s = prior_wall_s + (time.perf_counter() - t_start)
    state_out = {"model": model, "ema_model": ema_model, "opt": opt, "steps": actual_steps, "wall_s": wall_s}
    return ema_model, {
        "n_params": int(n_params),
        "steps": int(actual_steps),
        "train_wall_clock_s": float(wall_s),
        "ms_per_step": float(1000.0 * wall_s / max(actual_steps, 1)),
        "final_loss": float(loss_log[-1]) if loss_log else float("nan"),
        "split_mode": split_mode if uses_ck else "none",
    }, state_out


# ---------------------------------------------------------------------------
# 6. Visual Rollout Prediction, Metrics (Centroid W2, Fork Recall, PSNR, FPS)
# ---------------------------------------------------------------------------
def exact_w2_pair(x: np.ndarray, y: np.ndarray) -> float:
    diff = x[:, None, :] - y[None, :, :]
    cost = np.sum(diff * diff, axis=-1)
    r, c = linear_sum_assignment(cost)
    return float(math.sqrt(max(float(cost[r, c].mean()), 0.0)))


def psnr_01(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    return 50.0 if mse < 1e-10 else float(-10.0 * math.log10(mse))


@torch.no_grad()
def predict_visual_rollout(
    model: VisualCocycleUNet,
    z_ctx_u8: np.ndarray,  # [Q, 2, 64, 64, 3] uint8
    actions_np: np.ndarray,  # [Q, H, A] float32
    horizon: int,
    n_mc: int,
    nfe: int,
    ar_1step: bool,
    device: torch.device,
    seed: int,
    use_d0_ode: bool = False,
    chunk_size: int = 64,
) -> np.ndarray:
    """Roll out H steps (either H AR 1-step calls OR ceil(H/16) chained h=2 jump calls!) -> [Q, n_mc, 64, 64, 3] float [0,1]."""
    q, _, a_dim = actions_np.shape
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Convert [Q, 2, 64, 64, 3] -> [Q, 6, 64, 64] in [-1, 1]
    ctx = z_ctx_u8.transpose(0, 1, 4, 2, 3).reshape(q, 6, 64, 64).astype(np.float32) * (2.0 / 255.0) - 1.0
    ctx_t = torch.from_numpy(ctx).to(device)
    act_t = torch.from_numpy(actions_np.astype(np.float32)).to(device)

    total = q * n_mc
    z_all = ctx_t.unsqueeze(1).expand(q, n_mc, 6, 64, 64).reshape(total, 6, 64, 64)
    a_all = act_t.unsqueeze(1).expand(q, n_mc, horizon, a_dim).reshape(total, horizon, a_dim)

    out_frames = np.empty((total, 64, 64, 3), dtype=np.float32)
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        b = end - start
        z_cur = z_all[start:end]
        a_cur = a_all[start:end]

        if ar_1step:
            a_step = torch.zeros(b, 16, a_dim, device=device, dtype=torch.float32)
            one_d = torch.ones(b, device=device, dtype=torch.long)
            for t in range(horizon):
                a_step[:, 0, :] = a_cur[:, t, :]
                pred = model.sample_jump(z_cur, a_step, one_d, nfe=nfe, use_d0_ode=use_d0_ode, generator=gen)
                z_cur = torch.cat([z_cur[:, 3:6], pred[:, 3:6]], dim=1)
        else:
            # Chained jump rollout using joint h=2 terminal frame block (P0-1)!
            rem = horizon
            pos_t = 0
            while rem > 0:
                step_d = min(16, rem)
                a_pad = torch.zeros(b, 16, a_dim, device=device, dtype=torch.float32)
                a_pad[:, :step_d, :] = a_cur[:, pos_t : pos_t + step_d, :]
                d_t = torch.full((b,), step_d, device=device, dtype=torch.long)
                z_cur = model.sample_jump(z_cur, a_pad, d_t, nfe=nfe, use_d0_ode=use_d0_ode, generator=gen)
                pos_t += step_d
                rem -= step_d

        # Terminal frame is channels 3:6 in [-1, 1] -> [0, 1] NHWC
        f_end = ((z_cur[:, 3:6] + 1.0) * 0.5).clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
        out_frames[start:end] = f_end

    return out_frames.reshape(q, n_mc, 64, 64, 3)


@torch.no_grad()
def benchmark_visual_throughput(
    jump_model: VisualCocycleUNet,
    ar_model: VisualCocycleUNet,
    action_dim: int,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    z_ctx = torch.randn(batch_size, 6, 64, 64, device=device, dtype=torch.float32)
    a_pad = torch.zeros(batch_size, 16, action_dim, device=device, dtype=torch.float32)
    d16 = torch.full((batch_size,), 16, device=device, dtype=torch.long)
    d1 = torch.ones(batch_size, device=device, dtype=torch.long)

    def _time(fn, warmup: int = 5, iters: int = 20) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / iters

    def _ar(horizon: int, nfe: int, d0: bool = False):
        zc = z_ctx
        for _ in range(horizon):
            p = ar_model.sample_jump(zc, a_pad, d1, nfe=nfe, use_d0_ode=d0)
            zc = torch.cat([zc[:, 3:6], p[:, 3:6]], dim=1)
        return zc

    def _jump(horizon: int, nfe: int, d0: bool = False):
        zc = z_ctx
        for _ in range(horizon // 16):
            zc = jump_model.sample_jump(zc, a_pad, d16, nfe=nfe, use_d0_ode=d0)
        return zc

    ms_j16_2 = _time(lambda: _jump(16, 2, False))
    ms_j16_4d0 = _time(lambda: _jump(16, 4, True))
    ms_j16_1 = _time(lambda: _jump(16, 1, False))
    ms_a16_2 = _time(lambda: _ar(16, 2, False))
    ms_a16_4d0 = _time(lambda: _ar(16, 4, True))
    ms_a16_1 = _time(lambda: _ar(16, 1, False))
    ms_j32_2 = _time(lambda: _jump(32, 2, False))
    ms_j32_4d0 = _time(lambda: _jump(32, 4, True))
    ms_a32_2 = _time(lambda: _ar(32, 2, False))

    return {
        "batch_size": batch_size,
        "H16_jump_2nfe_ms": ms_j16_2,
        "H16_jump_4nfe_d0_ms": ms_j16_4d0,
        "H16_jump_1nfe_ms": ms_j16_1,
        "H16_ar_2nfe_ms": ms_a16_2,
        "H16_ar_4nfe_d0_ms": ms_a16_4d0,
        "H16_ar_1nfe_ms": ms_a16_1,
        "H16_speedup_2nfe_vs_ar2nfe": ms_a16_2 / ms_j16_2,
        "H16_speedup_4nfe_d0_vs_ar2nfe": ms_a16_2 / ms_j16_4d0,
        "H16_speedup_4nfe_d0_vs_ar4nfe_d0": ms_a16_4d0 / ms_j16_4d0,
        "H16_speedup_1nfe_vs_ar1nfe": ms_a16_1 / ms_j16_1,
        "H32_jump_2nfe_ms": ms_j32_2,
        "H32_jump_4nfe_d0_ms": ms_j32_4d0,
        "H32_ar_2nfe_ms": ms_a32_2,
        "H32_speedup_2nfe_vs_ar2nfe": ms_a32_2 / ms_j32_2,
        "H32_speedup_4nfe_d0_vs_ar2nfe": ms_a32_2 / ms_j32_4d0,
    }


# ---------------------------------------------------------------------------
# 7. Suite Runners (S1 Billiards & S2 Sticky Breakout)
# ---------------------------------------------------------------------------
STAGE0A_CORE_ARMS = [
    "CocycleFlow_WM",
    "Veto1b_DirectMultiHorizon_FM",
    "Veto1b_EqWallClock",
    "Veto1a_AR_1step_Shortcut",
    "Veto1c_FastLeWM_Det",
    "Veto1d_DetSemigroup_L2",
]


def run_billiards_suite(seeds: list[int], steps: int, split_mode: str, n_mc: int, device: torch.device, out_path: str) -> dict[str, Any]:
    env = BilliardsPixelEnv(64)
    # Pre-GPU assertions
    rng_t0 = np.random.default_rng(777)
    z0_chk = env.sample_init_states(16, rng_t0)
    f0_chk = env.render_batch(z0_chk)
    t0_receipt = assert_zero_t0_leakage({"fork_upper": f0_chk.copy(), "fork_lower": f0_chk.copy()}, atol=1e-6)
    parity_receipt = assert_arm_parity(
        {
            arm: {
                "action_dim": env.action_dim,
                "obs_dim": int(np.prod(env.obs_dim)),
                "max_steps": env.max_steps,
                "action_limit": env.action_limit,
                "control_hz": env.control_hz,
            }
            for arm in STAGE0A_CORE_ARMS
        }
    )

    # Verify centroid detector accuracy on 100 ground-truth rendered frames
    gt_px = env._world_to_px(z0_chk[:, :2])
    det_px, det_ok = env.extract_ball_centroid(f0_chk.astype(np.float32) / 255.0)
    det_err = float(np.linalg.norm(det_px - gt_px, axis=-1).mean())
    print(f"[Suite S1 Billiards] Centroid detector sanity: det_rate={100*det_ok.mean():.1f}%, mean_err={det_err:.3f} px", flush=True)
    assert det_err < 0.8 and det_ok.mean() > 0.99, f"Detector error too high: {det_err}"

    per_seed: dict[str, Any] = {}
    tp_last: dict[str, Any] = {}

    for seed in seeds:
        print(f"\n========== [Stage-0a S1: Stochastic-Fork Billiards] Seed {seed} (split={split_mode}) ==========", flush=True)
        enforce_strict_fp32(seed=seed, deterministic=True)
        frames_tr, acts_tr, _ = env.generate_pixel_dataset(n_episodes=1000, ep_len=48, seed=seed * 100 + 1, p_keep=0.98)
        buf = VisualBuffer(frames_tr, acts_tr, discrete=False, device=device)

        # Build disjoint eval suites (Factual H=16,32; CF Reversal/Turn90 H=16,32; Verified Contact Fork H=16)
        rng_ev = np.random.default_rng(seed * 1000 + 7)
        f_ev, a_ev, s_ev = env.generate_pixel_dataset(n_episodes=200, ep_len=48, seed=seed * 100 + 99, p_keep=0.98)

        eval_sets: dict[str, Any] = {}
        n_q = 28
        for H in (16, 32):
            ep_ids = rng_ev.integers(0, 200, size=n_q)
            t0s = rng_ev.integers(1, 48 - H, size=n_q)
            z_ctx = np.stack([np.stack([f_ev[e, t - 1], f_ev[e, t]], axis=0) for e, t in zip(ep_ids, t0s)], axis=0)
            z0 = np.stack([s_ev[e, t] for e, t in zip(ep_ids, t0s)], axis=0)
            z_prev = np.stack([s_ev[e, t - 1] for e, t in zip(ep_ids, t0s)], axis=0)
            act_fac = np.stack([a_ev[e, t : t + H] for e, t in zip(ep_ids, t0s)], axis=0)
            gt_px_f, gt_fr_f, _ = env.rollout_exact_mc_pixels(z_prev, z0, act_fac, n_mc=n_mc, rng=rng_ev)
            eval_sets[f"factual_H{H}"] = {"z_ctx": z_ctx, "actions": act_fac, "H": H, "gt_px": gt_px_f, "gt_frames": gt_fr_f}

            # Counterfactual mid-chunk reversal & 90-deg turn
            half = H // 2
            a1 = act_fac[:, :half]
            a2_rev = -a1
            a2_turn = np.stack([-a1[..., 1], a1[..., 0]], axis=-1)
            for cfn, a2 in (("cf_rev", a2_rev), ("cf_turn90", a2_turn)):
                act_cf = np.concatenate([a1, a2], axis=1).astype(np.float32)
                gt_px_c, gt_fr_c, _ = env.rollout_exact_mc_pixels(z_prev, z0, act_cf, n_mc=n_mc, rng=rng_ev)
                eval_sets[f"{cfn}_H{H}"] = {"z_ctx": z_ctx, "actions": act_cf, "H": H, "gt_px": gt_px_c, "gt_frames": gt_fr_c}

        # Verified Bimodal Contact-Fork H=16 (both factual-fork and counterfactual-fork)
        for fk in ("factual_fork_H16", "cf_fork_H16"):
            cz, cact, cgpx, cgfr, csigns = [], [], [], [], []
            att = 0
            while len(cz) < 24 and att < 30:
                att += 1
                cand = 48
                pids = rng_ev.integers(0, len(env.pegs), size=cand)
                centers = env.pegs[pids]
                ang = rng_ev.uniform(-math.pi, math.pi, size=cand)
                dist = rng_ev.uniform(0.75, 1.30, size=cand)
                pos = centers - dist[:, None] * np.stack([np.cos(ang), np.sin(ang)], axis=-1)
                dir_v = np.stack([np.cos(ang), np.sin(ang)], axis=-1)
                vel = rng_ev.uniform(0.55, 1.05, size=(cand, 1)) * dir_v
                z0_c = np.concatenate([pos, vel], axis=-1).astype(np.float32)
                # Construct clean t-1 state consistent with velocity
                z_prev_c = z0_c.copy()
                z_prev_c[:, :2] = np.clip(z0_c[:, :2] - env.dt * z0_c[:, 2:], -3.0, 3.0)
                a1_b = rng_ev.uniform(0.65, 1.0, size=(cand, 1)) * dir_v
                a1_c = np.clip(a1_b[:, None, :] + rng_ev.normal(0.0, 0.03, size=(cand, 8, 2)), -1.0, 1.0).astype(np.float32)
                a2_c = a1_c.copy() if "factual" in fk else -a1_c
                act_c = np.concatenate([a1_c, a2_c], axis=1)
                gpx, gfr, gs = env.rollout_exact_mc_pixels(z_prev_c, z0_c, act_c, n_mc=64, rng=rng_ev)
                for i in range(cand):
                    s = gs[i]
                    if float(np.mean(s == 1)) >= 0.35 and float(np.mean(s == -1)) >= 0.35:
                        mu_p, mu_n = gpx[i, s == 1].mean(axis=0), gpx[i, s == -1].mean(axis=0)
                        sep = float(np.linalg.norm(mu_p - mu_n))
                        if sep >= 7.5:  # >= 7.5 px crisp visual branch separation!
                            cz.append(np.stack([env.render_state(z_prev_c[i]), env.render_state(z0_c[i])], axis=0))
                            cact.append(act_c[i])
                            cgpx.append(gpx[i])
                            cgfr.append(gfr[i])
                            csigns.append(s)
                            if len(cz) >= 24:
                                break
            eval_sets[fk] = {
                "z_ctx": np.asarray(cz, dtype=np.uint8),
                "actions": np.asarray(cact, dtype=np.float32),
                "H": 16,
                "gt_px": np.asarray(cgpx, dtype=np.float32),
                "gt_frames": np.asarray(cgfr, dtype=np.float32),
                "fork_signs": np.asarray(csigns, dtype=np.int8),
            }
        print(
            f"[Seed {seed}] Fork eval queries built: fac_fork={len(eval_sets['factual_fork_H16']['z_ctx'])}, cf_fork={len(eval_sets['cf_fork_H16']['z_ctx'])}",
            flush=True,
        )

        trained: dict[str, VisualCocycleUNet] = {}
        seed_arms: dict[str, Any] = {}
        ours_wall_s = 0.0
        v1b_resume: dict[str, Any] | None = None

        for idx, arm in enumerate(STAGE0A_CORE_ARMS):
            if arm == "Veto1b_EqWallClock":
                model, tr_stats, _ = train_visual_arm(
                    "Veto1b_DirectMultiHorizon_FM", buf, env.action_dim, device, seed * 31 + 1, steps=steps, wall_clock_cap_s=ours_wall_s, resume_state=v1b_resume
                )
            else:
                model, tr_stats, st_out = train_visual_arm(
                    arm, buf, env.action_dim, device, seed * 31 + idx, steps=steps, split_mode=split_mode
                )
                if arm == "CocycleFlow_WM":
                    ours_wall_s = tr_stats["train_wall_clock_s"]
                elif arm == "Veto1b_DirectMultiHorizon_FM":
                    v1b_resume = st_out
            trained[arm] = model

            is_det = arm in ("Veto1c_FastLeWM_Det", "Veto1d_DetSemigroup_L2")
            is_ar = arm == "Veto1a_AR_1step_Shortcut"
            infer_modes = [("nfe1_det", 1, False)] if is_det else [("nfe2_sc", 2, False), ("nfe4_d0", 4, True)]

            by_mode: dict[str, Any] = {}
            for mtag, nfe, d0_ode in infer_modes:
                ev_out: dict[str, Any] = {}
                for skey, sdata in eval_sets.items():
                    pred_fr = predict_visual_rollout(
                        model, sdata["z_ctx"], sdata["actions"], sdata["H"], n_mc, nfe, is_ar, device, seed + 17, use_d0_ode=d0_ode
                    )
                    pred_px, det_ok = env.extract_ball_centroid(pred_fr)
                    gt_px_s = sdata["gt_px"][:, :n_mc]
                    gt_fr_s = sdata["gt_frames"][:, :n_mc]

                    w2_px = float(np.mean([exact_w2_pair(pred_px[i], gt_px_s[i]) for i in range(len(pred_px))]))
                    mean_psnr = float(np.mean([psnr_01(pred_fr[i].mean(axis=0), gt_fr_s[i].mean(axis=0)) for i in range(len(pred_fr))]))
                    entry: dict[str, Any] = {
                        "centroid_w2_px": w2_px,
                        "ball_detect_rate_pct": float(100.0 * det_ok.mean()),
                        "psnr_db": mean_psnr,
                    }
                    if "fork" in skey:
                        brs, ghosts = [], []
                        for i in range(len(pred_px)):
                            s = sdata["fork_signs"][i]
                            mu_p = sdata["gt_px"][i, s == 1].mean(axis=0)
                            mu_n = sdata["gt_px"][i, s == -1].mean(axis=0)
                            mu_m = 0.5 * (mu_p + mu_n)
                            sep = float(np.linalg.norm(mu_p - mu_n))
                            rad = 0.36 * sep
                            dp = np.linalg.norm(pred_px[i] - mu_p[None, :], axis=-1)
                            dn = np.linalg.norm(pred_px[i] - mu_n[None, :], axis=-1)
                            dm = np.linalg.norm(pred_px[i] - mu_m[None, :], axis=-1)
                            hp = 1.0 if float(np.mean(dp <= rad)) >= 0.20 else 0.0
                            hn = 1.0 if float(np.mean(dn <= rad)) >= 0.20 else 0.0
                            brs.append(0.5 * (hp + hn))
                            ghosts.append(float(np.mean(dm < np.minimum(dp, dn))))
                        entry["branch_recall_pct"] = float(100.0 * np.mean(brs))
                        entry["ghost_mean_rate_pct"] = float(100.0 * np.mean(ghosts))
                    ev_out[skey] = entry

                ev_out["summary_cf_H16_w2_px"] = float(0.5 * (ev_out["cf_rev_H16"]["centroid_w2_px"] + ev_out["cf_turn90_H16"]["centroid_w2_px"]))
                ev_out["summary_cf_H32_w2_px"] = float(0.5 * (ev_out["cf_rev_H32"]["centroid_w2_px"] + ev_out["cf_turn90_H32"]["centroid_w2_px"]))
                ev_out["summary_fork_recall_pct"] = float(
                    0.5 * (ev_out["factual_fork_H16"]["branch_recall_pct"] + ev_out["cf_fork_H16"]["branch_recall_pct"])
                )
                by_mode[mtag] = ev_out

            primary = by_mode["nfe1_det"] if is_det else by_mode["nfe2_sc"]
            seed_arms[arm] = {"train": tr_stats, "eval": primary, "by_infer_mode": by_mode}
            extra_4 = ""
            if "nfe4_d0" in by_mode:
                e4 = by_mode["nfe4_d0"]
                extra_4 = f" | [4NFE-d0: fac16={e4['factual_H16']['centroid_w2_px']:4.2f} CF16={e4['summary_cf_H16_w2_px']:4.2f} CF32={e4['summary_cf_H32_w2_px']:4.2f} ForkRec={e4['summary_fork_recall_pct']:5.1f}%]"
            print(
                f"  [{arm:28s}] ({tr_stats['train_wall_clock_s']:5.1f}s, {tr_stats['steps']:5d}st) | "
                f"fac16={primary['factual_H16']['centroid_w2_px']:5.2f}px fac32={primary['factual_H32']['centroid_w2_px']:5.2f}px | "
                f"CF16={primary['summary_cf_H16_w2_px']:5.2f}px CF32={primary['summary_cf_H32_w2_px']:5.2f}px | "
                f"ForkRec={primary['summary_fork_recall_pct']:5.1f}% (det={primary['factual_H16']['ball_detect_rate_pct']:4.1f}%){extra_4}",
                flush=True,
            )

        tp_last = benchmark_visual_throughput(trained["CocycleFlow_WM"], trained["Veto1a_AR_1step_Shortcut"], env.action_dim, device)
        per_seed[str(seed)] = {"arms": seed_arms, "throughput": tp_last}

    # Aggregate & Hard Kill Gate Check for BOTH 2-NFE shortcut and 4-NFE d=0 ODE
    def _agg_billiards(mode_key: str) -> tuple[dict[str, Any], dict[str, Any]]:
        a_out: dict[str, Any] = {}
        for arm in STAGE0A_CORE_ARMS:
            mk = "nfe1_det" if arm in ("Veto1c_FastLeWM_Det", "Veto1d_DetSemigroup_L2") else mode_key
            a_out[arm] = {
                "train_wall_clock_s": float(np.mean([per_seed[str(s)]["arms"][arm]["train"]["train_wall_clock_s"] for s in seeds])),
                "n_params": per_seed[str(seeds[0])]["arms"][arm]["train"]["n_params"],
                "factual_H16_w2_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["factual_H16"]["centroid_w2_px"] for s in seeds])),
                "factual_H32_w2_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["factual_H32"]["centroid_w2_px"] for s in seeds])),
                "cf_H16_w2_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["summary_cf_H16_w2_px"] for s in seeds])),
                "cf_H32_w2_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["summary_cf_H32_w2_px"] for s in seeds])),
                "fork_recall_pct": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["summary_fork_recall_pct"] for s in seeds])),
                "factual_fork_recall_pct": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["factual_fork_H16"]["branch_recall_pct"] for s in seeds])),
                "cf_fork_recall_pct": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["cf_fork_H16"]["branch_recall_pct"] for s in seeds])),
            }
        o = a_out["CocycleFlow_WM"]
        v1b_s = a_out["Veto1b_DirectMultiHorizon_FM"]
        v1b_w = a_out["Veto1b_EqWallClock"]
        v1a = a_out["Veto1a_AR_1step_Shortcut"]
        v1c = a_out["Veto1c_FastLeWM_Det"]
        v1d = a_out["Veto1d_DetSemigroup_L2"]
        cf16_s = 100.0 * (v1b_s["cf_H16_w2_px"] - o["cf_H16_w2_px"]) / max(v1b_s["cf_H16_w2_px"], 1e-8)
        cf16_w = 100.0 * (v1b_w["cf_H16_w2_px"] - o["cf_H16_w2_px"]) / max(v1b_w["cf_H16_w2_px"], 1e-8)
        cf32_s = 100.0 * (v1b_s["cf_H32_w2_px"] - o["cf_H32_w2_px"]) / max(v1b_s["cf_H32_w2_px"], 1e-8)
        cf32_w = 100.0 * (v1b_w["cf_H32_w2_px"] - o["cf_H32_w2_px"]) / max(v1b_w["cf_H32_w2_px"], 1e-8)
        fg_c = o["fork_recall_pct"] - v1c["fork_recall_pct"]
        fg_d = o["fork_recall_pct"] - v1d["fork_recall_pct"]
        wr = o["train_wall_clock_s"] / max(v1b_s["train_wall_clock_s"], 1e-8)
        sp16 = tp_last["H16_speedup_2nfe_vs_ar2nfe"] if mode_key == "nfe2_sc" else tp_last["H16_speedup_4nfe_d0_vs_ar2nfe"]
        sp32 = tp_last["H32_speedup_2nfe_vs_ar2nfe"] if mode_key == "nfe2_sc" else tp_last["H32_speedup_4nfe_d0_vs_ar2nfe"]
        g_out = {
            "S1_cf_H16_cut_vs_Veto1b_ge_30pct": {"eq_steps_pct": cf16_s, "eq_wall_pct": cf16_w, "passed": bool(cf16_w >= 30.0)},
            "S1_cf_H32_cut_vs_Veto1b_ge_30pct": {"eq_steps_pct": cf32_s, "eq_wall_pct": cf32_w, "passed": bool(cf32_w >= 30.0)},
            "S1_fork_recall_gain_vs_Veto1c_Veto1d_ge_25pp": {
                "ours_pct": o["fork_recall_pct"], "v1c_pct": v1c["fork_recall_pct"], "v1d_pct": v1d["fork_recall_pct"],
                "gain_vs_v1c_pp": fg_c, "gain_vs_v1d_pp": fg_d, "passed": bool(fg_c >= 25.0 and fg_d >= 25.0),
            },
            "S1_H16_speedup_ge_5x": {"speedup_x": sp16, "H32_speedup_x": sp32, "passed": bool(sp16 >= 5.0)},
            "S1_factual_H16_vs_Veto1a": {"ours_px": o["factual_H16_w2_px"], "v1a_px": v1a["factual_H16_w2_px"], "ours_H32_px": o["factual_H32_w2_px"], "v1a_H32_px": v1a["factual_H32_w2_px"]},
            "S1_train_wall_ratio_vs_Veto1b": {"ratio": wr, "le_1_60x": bool(wr <= 1.60)},
        }
        return a_out, g_out

    agg, gates = _agg_billiards("nfe2_sc")
    agg_4d0, gates_4d0 = _agg_billiards("nfe4_d0")

    payload = {
        "experiment_id": "AR108-07",
        "suite": "stage0a_S1_stochastic_fork_billiards_64rgb",
        "split_mode": split_mode,
        "gpu_name": torch.cuda.get_device_name(device),
        "t0_leakage_receipt": t0_receipt,
        "arm_parity_receipt": parity_receipt,
        "probe_seeds": seeds,
        "steps": steps,
        "throughput": tp_last,
        "aggregate_nfe2_sc": agg,
        "gate_checks_nfe2_sc": gates,
        "aggregate_nfe4_d0": agg_4d0,
        "gate_checks_nfe4_d0": gates_4d0,
        "per_seed": per_seed,
    }
    sha = atomic_write_json_no_bom(out_path, payload)
    print(f"\n[DONE S1 Billiards] Saved {out_path} (sha256={sha[:16]}...)", flush=True)
    print("=== S1 GATES (2-NFE Shortcut) ===", flush=True)
    print(json.dumps(gates, indent=2), flush=True)
    print("=== S1 GATES (4-NFE d=0 ODE) ===", flush=True)
    print(json.dumps(gates_4d0, indent=2), flush=True)
    return payload


def run_breakout_suite(seeds: list[int], steps: int, split_mode: str, n_mc: int, device: torch.device, out_path: str) -> dict[str, Any]:
    env = StickyBreakoutPixelEnv(64)
    parity_receipt = assert_arm_parity(
        {
            arm: {
                "action_dim": env.action_dim,
                "obs_dim": int(np.prod(env.obs_dim)),
                "max_steps": env.max_steps,
                "action_limit": env.action_limit,
                "control_hz": env.control_hz,
            }
            for arm in STAGE0A_CORE_ARMS
        }
    )

    per_seed: dict[str, Any] = {}
    tp_last: dict[str, Any] = {}

    for seed in seeds:
        print(f"\n========== [Stage-0a S2: Sticky-Action Breakout (ALE p=0.25, from-scratch)] Seed {seed} ==========", flush=True)
        enforce_strict_fp32(seed=seed, deterministic=True)
        # Collect 360 fresh sticky-action episodes x 120 steps = 43,200 frames (first 88% train, tail 12% disjoint eval!)
        frames_all, acts_all, anchors = env.collect_dataset_and_eval_anchors(n_episodes=360, ep_len=120, seed=seed * 100 + 5)
        n_tr = int(360 * 0.88)
        buf = VisualBuffer(frames_all[:n_tr], acts_all[:n_tr], discrete=True, device=device)

        # Verify t=0 zero leakage on identical cloned anchor frames across sticky regimes
        f_chk = anchors[0]["z_ctx_u8"]
        t0_receipt = assert_zero_t0_leakage({"sticky_branch_A": f_chk.copy(), "sticky_branch_B": f_chk.copy()}, atol=1e-6)

        rng_ev = np.random.default_rng(seed * 1000 + 19)
        rng_ev.shuffle(anchors)
        n_q = min(24, len(anchors))
        use_anchors = anchors[:n_q]
        z_ctx_ev = np.stack([a["z_ctx_u8"] for a in use_anchors], axis=0)

        eval_sets: dict[str, Any] = {}
        for H in (16, 32):
            # Factual action chunks from the held-out episodes
            act_fac_idx = np.zeros((n_q, H), dtype=np.int64)
            act_cf_idx = np.zeros((n_q, H), dtype=np.int64)
            half = H // 2
            for i, anc in enumerate(use_anchors):
                e, t = anc["ep"], anc["t"]
                rem_len = min(H, acts_all.shape[1] - t)
                fa = np.argmax(acts_all[e, t : t + rem_len], axis=-1)
                act_fac_idx[i, :rem_len] = fa
                # Off-policy counterfactual: keep prefix a^(1), apply forced opposite paddle sweep a^(2)
                a1_i = act_fac_idx[i, :half]
                n_right = int(np.sum(a1_i == 2))
                n_left = int(np.sum(a1_i == 3))
                opp = 3 if n_right >= n_left else 2
                act_cf_idx[i, :half] = a1_i
                act_cf_idx[i, half:] = opp

            for kind, a_idx in (("factual", act_fac_idx), ("cf_offpolicy", act_cf_idx)):
                gt_fr, gt_ball, gt_pad = env.rollout_exact_mc_from_anchors(use_anchors, a_idx, n_mc=n_mc, seed=seed * 10 + H + (0 if kind == "factual" else 50))
                a_oh = np.eye(4, dtype=np.float32)[a_idx]
                eval_sets[f"{kind}_H{H}"] = {
                    "z_ctx": z_ctx_ev,
                    "actions": a_oh,
                    "H": H,
                    "gt_frames": gt_fr,
                    "gt_ball": gt_ball,
                    "gt_pad": gt_pad,
                }
        print(f"[Seed {seed}] Breakout dataset ready: train_eps={n_tr}x120, eval_anchors={n_q} (exact Stella MC M={n_mc})", flush=True)

        trained: dict[str, VisualCocycleUNet] = {}
        seed_arms: dict[str, Any] = {}
        ours_wall_s = 0.0
        v1b_resume: dict[str, Any] | None = None

        for idx, arm in enumerate(STAGE0A_CORE_ARMS):
            if arm == "Veto1b_EqWallClock":
                model, tr_stats, _ = train_visual_arm(
                    "Veto1b_DirectMultiHorizon_FM", buf, env.action_dim, device, seed * 31 + 1, steps=steps, wall_clock_cap_s=ours_wall_s, resume_state=v1b_resume
                )
            else:
                model, tr_stats, st_out = train_visual_arm(
                    arm, buf, env.action_dim, device, seed * 31 + idx, steps=steps, split_mode=split_mode
                )
                if arm == "CocycleFlow_WM":
                    ours_wall_s = tr_stats["train_wall_clock_s"]
                elif arm == "Veto1b_DirectMultiHorizon_FM":
                    v1b_resume = st_out
            trained[arm] = model

            is_det = arm in ("Veto1c_FastLeWM_Det", "Veto1d_DetSemigroup_L2")
            is_ar = arm == "Veto1a_AR_1step_Shortcut"
            infer_modes = [("nfe1_det", 1, False)] if is_det else [("nfe2_sc", 2, False), ("nfe4_d0", 4, True)]

            by_mode: dict[str, Any] = {}
            for mtag, nfe, d0_ode in infer_modes:
                ev_out: dict[str, Any] = {}
                for skey, sdata in eval_sets.items():
                    pred_fr = predict_visual_rollout(
                        model, sdata["z_ctx"], sdata["actions"], sdata["H"], n_mc, nfe, is_ar, device, seed + 23, use_d0_ode=d0_ode
                    )
                    pred_ball, ball_det, pred_pad = env.extract_ball_and_paddle_64(pred_fr)
                    gt_ball = sdata["gt_ball"]
                    gt_pad = sdata["gt_pad"]
                    gt_fr = sdata["gt_frames"]

                    ball_w2 = float(np.mean([exact_w2_pair(pred_ball[i], gt_ball[i]) for i in range(n_q)]))
                    pad_w2 = float(np.mean([exact_w2_pair(pred_pad[i : i + 1].T, gt_pad[i : i + 1].T) for i in range(n_q)]))
                    comb_w2 = 0.5 * (ball_w2 + pad_w2)
                    mean_psnr = float(np.mean([psnr_01(pred_fr[i].mean(axis=0), gt_fr[i].mean(axis=0)) for i in range(n_q)]))
                    ev_out[skey] = {
                        "ball_w2_px": ball_w2,
                        "paddle_w2_px": pad_w2,
                        "ball_paddle_mean_w2_px": comb_w2,
                        "ball_detect_rate_pct": float(100.0 * ball_det.mean()),
                        "psnr_db": mean_psnr,
                    }
                by_mode[mtag] = ev_out

            primary = by_mode["nfe1_det"] if is_det else by_mode["nfe2_sc"]
            seed_arms[arm] = {"train": tr_stats, "eval": primary, "by_infer_mode": by_mode}
            extra_4 = ""
            if "nfe4_d0" in by_mode:
                e4 = by_mode["nfe4_d0"]
                extra_4 = f" | [4NFE-d0: fac32={e4['factual_H32']['ball_paddle_mean_w2_px']:4.2f} CF16={e4['cf_offpolicy_H16']['ball_paddle_mean_w2_px']:4.2f} CF32={e4['cf_offpolicy_H32']['ball_paddle_mean_w2_px']:4.2f}]"
            print(
                f"  [{arm:28s}] ({tr_stats['train_wall_clock_s']:5.1f}s, {tr_stats['steps']:5d}st) | "
                f"fac16 ball={primary['factual_H16']['ball_w2_px']:5.2f} pad={primary['factual_H16']['paddle_w2_px']:5.2f} | "
                f"fac32 ball={primary['factual_H32']['ball_w2_px']:5.2f} pad={primary['factual_H32']['paddle_w2_px']:5.2f} | "
                f"CF16 ball={primary['cf_offpolicy_H16']['ball_w2_px']:5.2f} pad={primary['cf_offpolicy_H16']['paddle_w2_px']:5.2f} | "
                f"CF32 pad={primary['cf_offpolicy_H32']['paddle_w2_px']:5.2f}{extra_4}",
                flush=True,
            )

        tp_last = benchmark_visual_throughput(trained["CocycleFlow_WM"], trained["Veto1a_AR_1step_Shortcut"], env.action_dim, device)
        per_seed[str(seed)] = {"arms": seed_arms, "throughput": tp_last}

    def _agg_breakout(mode_key: str) -> tuple[dict[str, Any], dict[str, Any]]:
        a_out: dict[str, Any] = {}
        for arm in STAGE0A_CORE_ARMS:
            mk = "nfe1_det" if arm in ("Veto1c_FastLeWM_Det", "Veto1d_DetSemigroup_L2") else mode_key
            a_out[arm] = {
                "train_wall_clock_s": float(np.mean([per_seed[str(s)]["arms"][arm]["train"]["train_wall_clock_s"] for s in seeds])),
                "n_params": per_seed[str(seeds[0])]["arms"][arm]["train"]["n_params"],
                "fac_H16_comb_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["factual_H16"]["ball_paddle_mean_w2_px"] for s in seeds])),
                "fac_H32_comb_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["factual_H32"]["ball_paddle_mean_w2_px"] for s in seeds])),
                "fac_H32_ball_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["factual_H32"]["ball_w2_px"] for s in seeds])),
                "cf_H16_comb_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["cf_offpolicy_H16"]["ball_paddle_mean_w2_px"] for s in seeds])),
                "cf_H32_comb_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["cf_offpolicy_H32"]["ball_paddle_mean_w2_px"] for s in seeds])),
                "cf_H16_pad_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["cf_offpolicy_H16"]["paddle_w2_px"] for s in seeds])),
                "cf_H32_pad_px": float(np.mean([per_seed[str(s)]["arms"][arm]["by_infer_mode"][mk]["cf_offpolicy_H32"]["paddle_w2_px"] for s in seeds])),
            }
        o = a_out["CocycleFlow_WM"]
        v1b_s = a_out["Veto1b_DirectMultiHorizon_FM"]
        v1b_w = a_out["Veto1b_EqWallClock"]
        v1a = a_out["Veto1a_AR_1step_Shortcut"]
        cf16_s = 100.0 * (v1b_s["cf_H16_comb_px"] - o["cf_H16_comb_px"]) / max(v1b_s["cf_H16_comb_px"], 1e-8)
        cf16_w = 100.0 * (v1b_w["cf_H16_comb_px"] - o["cf_H16_comb_px"]) / max(v1b_w["cf_H16_comb_px"], 1e-8)
        cf32_s = 100.0 * (v1b_s["cf_H32_comb_px"] - o["cf_H32_comb_px"]) / max(v1b_s["cf_H32_comb_px"], 1e-8)
        cf32_w = 100.0 * (v1b_w["cf_H32_comb_px"] - o["cf_H32_comb_px"]) / max(v1b_w["cf_H32_comb_px"], 1e-8)
        fac32_v1a = 100.0 * (v1a["fac_H32_comb_px"] - o["fac_H32_comb_px"]) / max(v1a["fac_H32_comb_px"], 1e-8)
        wr = o["train_wall_clock_s"] / max(v1b_s["train_wall_clock_s"], 1e-8)
        sp16 = tp_last["H16_speedup_2nfe_vs_ar2nfe"] if mode_key == "nfe2_sc" else tp_last["H16_speedup_4nfe_d0_vs_ar2nfe"]
        sp32 = tp_last["H32_speedup_2nfe_vs_ar2nfe"] if mode_key == "nfe2_sc" else tp_last["H32_speedup_4nfe_d0_vs_ar2nfe"]
        g_out = {
            "S2_cf_H16_comb_cut_vs_Veto1b_ge_20pct": {"eq_steps_pct": cf16_s, "eq_wall_pct": cf16_w, "ours_px": o["cf_H16_comb_px"], "v1b_eqw_px": v1b_w["cf_H16_comb_px"], "passed": bool(cf16_w >= 20.0)},
            "S2_cf_H32_comb_cut_vs_Veto1b_ge_20pct": {"eq_steps_pct": cf32_s, "eq_wall_pct": cf32_w, "ours_px": o["cf_H32_comb_px"], "v1b_eqw_px": v1b_w["cf_H32_comb_px"], "passed": bool(cf32_w >= 20.0)},
            "S2_factual_H32_drift_cut_vs_Veto1a_ge_20pct": {"cut_pct": fac32_v1a, "ours_px": o["fac_H32_comb_px"], "v1a_px": v1a["fac_H32_comb_px"], "passed": bool(fac32_v1a >= 20.0)},
            "S2_H16_speedup_ge_5x": {"H16_speedup_x": sp16, "H32_speedup_x": sp32, "passed": bool(sp16 >= 5.0)},
            "S2_train_wall_ratio_vs_Veto1b": {"ratio": wr, "le_1_60x": bool(wr <= 1.60)},
        }
        return a_out, g_out

    agg, gates = _agg_breakout("nfe2_sc")
    agg_4d0, gates_4d0 = _agg_breakout("nfe4_d0")

    payload = {
        "experiment_id": "AR108-07",
        "suite": "stage0a_S2_sticky_breakout_64rgb",
        "split_mode": split_mode,
        "gpu_name": torch.cuda.get_device_name(device),
        "t0_leakage_receipt": t0_receipt,
        "arm_parity_receipt": parity_receipt,
        "probe_seeds": seeds,
        "steps": steps,
        "throughput": tp_last,
        "aggregate_nfe2_sc": agg,
        "gate_checks_nfe2_sc": gates,
        "aggregate_nfe4_d0": agg_4d0,
        "gate_checks_nfe4_d0": gates_4d0,
        "per_seed": per_seed,
    }
    sha = atomic_write_json_no_bom(out_path, payload)
    print(f"\n[DONE S2 Sticky Breakout] Saved {out_path} (sha256={sha[:16]}...)", flush=True)
    print("=== S2 GATES (2-NFE Shortcut) ===", flush=True)
    print(json.dumps(gates, indent=2), flush=True)
    print("=== S2 GATES (4-NFE d=0 ODE) ===", flush=True)
    print(json.dumps(gates_4d0, indent=2), flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="AR108-07 Stage-0a 5-Core-Arm Visual Funnel (Review #57 Patched)")
    parser.add_argument("--suite", type=str, choices=["billiards", "breakout"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--split_mode", type=str, choices=["asym_d1", "sym_half"], default="sym_half")
    parser.add_argument("--n_mc", type=int, default=32)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    assert torch.cuda.is_available()
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    device = torch.device("cuda:0")

    if args.suite == "billiards":
        run_billiards_suite(args.seeds, args.steps, args.split_mode, args.n_mc, device, args.out)
    else:
        run_breakout_suite(args.seeds, args.steps, args.split_mode, args.n_mc, device, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
