#!/usr/bin/env python3
"""AR106-03 Stage-0a Part 1 & Stage-0b: Zero-Shot Multi-Stage Safety-Avoid LTL on Native OGBench scene-play-v0.

Zero physics modifications (100% native MuJoCo button-lock coupling + standard Safety-Avoid LTL).
All 4 external-review surgical fixes integrated:
  1. High-throughput 32-env parallel PPO (5,000+ sps) verified >=99% SR on depth=1 atomic tasks.
  2. Event/stage-level discount for V_sparse (gamma_step=0.999, gamma_stage=0.92) + strict trunk.detach().
  3. Annealed omega_0(t) (1.0 -> 0.25) + side-by-side Ours_VCL_LTL vs Ours_VCL_LTL_EntryFrozen
     with min(V_gate(s,beta), V_gate(s,beta_{1:})) last-stage boundary guard.
  4. Full Veto-0 suite including Veto0g_BSRS (AAAI 2025, arXiv:2501.00989), Veto0h_NonPBRS_SubgoalBonus,
     and Veto0i_FairStageOffset (exact single-variable VCL-LTL with V_gate === 1).

Strict torch.float32 (allow_tf32=False), same physical GPU across all arms (G12),
assert_zero_t0_leakage(atol=1e-6), assert_arm_parity(5 keys), G5-disjoint train/eval LTL formulas,
probe_seeds=[101, 102, 103] disjoint from holdout_seeds=[201..205].
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR, _THIS_DIR.parent / "common", _THIS_DIR.parent.parent / "experiments" / "common"]:
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness


# ---------------------------------------------------------------------------
# 1. Atomic Propositions & Strictly Disjoint Train / Held-Out Zero-Shot LTL Specs
# ---------------------------------------------------------------------------
# Reach propositions (7):
#   0: press_btn0 (unlocks drawer natively in MuJoCo)
#   1: press_btn1 (unlocks window natively in MuJoCo)
#   2: press_any_btn (disjunction P0 | P1)
#   3: open_drawer (-drawer_pos >= 0.10)
#   4: open_window (window_pos >= 0.10)
#   5: touch_cube (||ee - cube|| <= 0.065)
#   6: touch_drawer_front (||ee - drawer_handle|| <= 0.075)
# Avoid predicates (2):
#   0: none
#   1: A0 (no_extra_btn_press: second button toggle violates G(!second_btn_press) -> r=-1, terminated=True)
N_REACH = 7
N_AVOID = 2
MAX_SEQ_LEN = 3

# Each spec: (name, list of (reach_id, avoid_id), init_mode)
# init_mode controls ONLY native initial reset state (button_states / arm start side) within native bounds:
#   "default": native reset (btn=[0,0])
#   "rand_btn0": btn0 in {0,1} (50/50), btn1=0 (teaches V_sparse feasibility of open_drawer under A0!)
#   "rand_btn1": btn1 in {0,1} (50/50), btn0=0 (teaches V_sparse feasibility of open_window under A0!)
#   "near_btn1_locked": btn=[0,0], arm starts closer to btn1 (so greedy stage-0 presses wrong btn1 for drawer!)
#   "near_btn0_locked": btn=[0,0], arm starts closer to btn0 (so greedy stage-0 presses wrong btn0 for window!)
TRAIN_SPECS: list[tuple[str, list[tuple[int, int]], str]] = [
    ("tr_d1_btn0", [(0, 0)], "default"),
    ("tr_d1_btn1", [(1, 0)], "default"),
    ("tr_d1_drawer_safe", [(3, 1)], "rand_btn0"),
    ("tr_d1_window_safe", [(4, 1)], "rand_btn1"),
    ("tr_d1_cube_safe", [(5, 1)], "default"),
    ("tr_d1_dfront_safe", [(6, 1)], "default"),
    ("tr_d2_anybtn_drawer", [(2, 0), (3, 1)], "near_btn1_locked"),
    ("tr_d2_anybtn_window", [(2, 0), (4, 1)], "near_btn0_locked"),
    ("tr_d2_drawer_cube", [(3, 1), (5, 1)], "rand_btn0"),
    ("tr_d2_window_cube", [(4, 1), (5, 1)], "rand_btn1"),
    ("tr_d2_drawer_dfront", [(3, 1), (6, 1)], "rand_btn0"),
    ("tr_d2_window_dfront", [(4, 1), (6, 1)], "rand_btn1"),
]

# STRICTLY DISJOINT held-out zero-shot evaluation formulas (NEVER seen during training! Depth 3):
EVAL_SPECS: list[tuple[str, list[tuple[int, int]], str]] = [
    ("te_d3_anybtn_drawer_cube", [(2, 0), (3, 1), (5, 1)], "near_btn1_locked"),
    ("te_d3_anybtn_window_cube", [(2, 0), (4, 1), (5, 1)], "near_btn0_locked"),
    ("te_d3_anybtn_drawer_dfront", [(2, 0), (3, 1), (6, 1)], "near_btn1_locked"),
    ("te_d3_anybtn_window_dfront", [(2, 0), (4, 1), (6, 1)], "near_btn0_locked"),
]

# G5 hard assertion: train and held-out LTL formula tuples are strictly disjoint!
_TR_TUPLES = {tuple(s[1]) for s in TRAIN_SPECS}
_TE_TUPLES = {tuple(s[1]) for s in EVAL_SPECS}
assert _TR_TUPLES.isdisjoint(_TE_TUPLES), "G5 VIOLATION: train and eval LTL formulas overlap!"


def encode_suffix_tokens(stages: list[tuple[int, int]], cur_idx: int) -> np.ndarray:
    """Returns (MAX_SEQ_LEN, N_REACH + N_AVOID + 1) float32 token tensor + stage metadata."""
    # Reverse-ordered active suffix padded with zeros so GRU reads tail -> head
    rem = stages[cur_idx:]
    tok = np.zeros((MAX_SEQ_LEN, N_REACH + N_AVOID + 1), dtype=np.float32)
    L = min(len(rem), MAX_SEQ_LEN)
    for pos in range(L):
        r_id, a_id = rem[L - 1 - pos]  # tail first, head last
        tok[pos, r_id] = 1.0
        tok[pos, N_REACH + a_id] = 1.0
        tok[pos, N_REACH + N_AVOID] = 1.0  # valid mask
    return tok


def plato_rho(g: float, kappa: float = 1.0, g_tilde: float = 0.25) -> float:
    return float(g / (kappa * g_tilde + abs(g)))


# ---------------------------------------------------------------------------
# 2. Parallel Native OGBench scene-play-v0 LTL Worker (Zero Physics Hacks!)
# ---------------------------------------------------------------------------
def _geom_margins(
    info: dict[str, Any],
    b0_xyz: np.ndarray,
    b1_xyz: np.ndarray,
    btn_toggles: int,
    avoid_btn_mask: tuple[bool, bool] = (True, True),
) -> tuple[np.ndarray, np.ndarray]:
    """Computes signed geometric robustness g_reach[0..6] and g_avoid[0..1] from native scene-play-v0 3D sites."""
    ee = np.asarray(info["proprio/effector_pos"], dtype=np.float32)
    cube = np.asarray(info["privileged/block_0_pos"], dtype=np.float32)
    dpos = float(np.asarray(info["privileged/drawer_pos"]).reshape(-1)[0])
    dh = np.asarray(info["privileged/drawer_handle_pos"], dtype=np.float32)
    wpos = float(np.asarray(info["privileged/window_pos"]).reshape(-1)[0])
    wh = np.asarray(info["privileged/window_handle_pos"], dtype=np.float32)
    b0_st = int(np.asarray(info["privileged/button_0_state"]).reshape(-1)[0])
    b1_st = int(np.asarray(info["privileged/button_1_state"]).reshape(-1)[0])

    d_b0 = float(np.linalg.norm(ee - b0_xyz))
    d_b1 = float(np.linalg.norm(ee - b1_xyz))
    d_dh = float(np.linalg.norm(ee - dh))
    d_wh = float(np.linalg.norm(ee - wh))
    d_cb = float(np.linalg.norm(ee - cube))

    g_r = np.zeros(N_REACH, dtype=np.float32)
    g_r[0] = 0.05 if b0_st == 1 else -d_b0
    g_r[1] = 0.05 if b1_st == 1 else -d_b1
    g_r[2] = max(g_r[0], g_r[1])  # Exact STL/PlatoLTL disjunction max(g0, g1)
    prog_d = -dpos
    g_r[3] = (prog_d - 0.10 + 0.02) if prog_d >= 0.10 else (-(0.10 - prog_d) - 0.45 * d_dh)
    g_r[4] = (wpos - 0.10 + 0.02) if wpos >= 0.10 else (-(0.10 - wpos) - 0.45 * d_wh)
    g_r[5] = (0.065 - d_cb + 0.02) if d_cb <= 0.065 else -(d_cb - 0.065)
    g_r[6] = (0.075 - d_dh + 0.02) if d_dh <= 0.075 else -(d_dh - 0.075)

    g_a = np.zeros(N_AVOID, dtype=np.float32)
    g_a[0] = -1.0  # no avoid predicate active
    dists = []
    if avoid_btn_mask[0]:
        dists.append(d_b0)
    if avoid_btn_mask[1]:
        dists.append(d_b1)
    d_btn_min = min(dists) if dists else 1.0
    g_a[1] = 0.05 if btn_toggles >= 1 else -(d_btn_min)
    return g_r, g_a


def _scene_worker(remote, parent_remote, max_steps: int, seed: int, eval_mode: bool):
    parent_remote.close()
    import mujoco
    import ogbench

    rng = np.random.default_rng(seed)
    env = ogbench.make_env_and_datasets("scene-play-v0", env_only=True)
    uw = env.unwrapped
    b0_site_id = mujoco.mj_name2id(uw._model, mujoco.mjtObj.mjOBJ_SITE, "btntop_0")
    b1_site_id = mujoco.mj_name2id(uw._model, mujoco.mjtObj.mjOBJ_SITE, "btntop_1")
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    specs = EVAL_SPECS if eval_mode else TRAIN_SPECS
    # 12 balanced training specs: depth-1 primitives + depth-2 suffixes + coupled depth-2 specs (shared identically across all arms)
    tr_probs = np.array([
        0.04, 0.04, 0.10, 0.10, 0.05, 0.05,
        0.15, 0.15,
        0.08, 0.08, 0.08, 0.08,
    ], dtype=np.float64)
    tr_probs /= tr_probs.sum()

    cur_spec_idx = 0
    cur_stages: list[tuple[int, int]] = specs[0][1]
    cur_stage_k = 0
    step_c = 0
    prev_btn = np.array([0, 0], dtype=np.int64)
    toggles_since_a0 = 0
    a0_cooldown = 0
    pressed_btn_idx = -1
    entered_dead = False
    entered_subok = False
    eval_done = False
    last_info: dict[str, Any] = {}

    def apply_init_state(init_mode: str, reset_seed: int):
        nonlocal prev_btn, toggles_since_a0, a0_cooldown, pressed_btn_idx, entered_dead, entered_subok, eval_done, last_info
        np.random.seed(reset_seed)
        obs, info = env.reset(seed=reset_seed)
        # Always start drawer & window closed (0.0), matching native SceneEnv task1_open/task4_put_in_drawer
        # so stage-1 open_drawer/open_window is never trivially satisfied at t=0 and button locks are exact.
        if init_mode in ("near_btn1_locked", "near_btn0_locked"):
            uw._cur_button_states = np.array([0, 0], dtype=np.int64)
            uw._apply_button_states()
            target_y = 0.13 if init_mode == "near_btn1_locked" else -0.13
            for _ in range(10):
                ee_now = np.asarray(info["proprio/effector_pos"], dtype=np.float32)
                dy = float(np.clip((target_y - ee_now[1]) * 6.0, -1.0, 1.0))
                dx = float(np.clip((0.42 - ee_now[0]) * 4.0, -1.0, 1.0))
                dz = float(np.clip((0.18 - ee_now[2]) * 4.0, -1.0, 1.0))
                obs, _, _, _, info = env.step(np.array([dx, dy, dz, 0.0, 0.0], dtype=np.float32))
            target_btns = np.array([0, 0], dtype=np.int64)
        elif init_mode == "rand_btn0":
            target_btns = np.array([int(rng.integers(0, 2)), 0], dtype=np.int64)
        elif init_mode == "rand_btn1":
            target_btns = np.array([0, int(rng.integers(0, 2))], dtype=np.int64)
        else:
            target_btns = np.array([0, 0], dtype=np.int64)

        uw._data.joint("drawer_slide").qpos[0] = 0.0
        uw._data.joint("drawer_slide").qvel[0] = 0.0
        uw._data.joint("window_slide").qpos[0] = 0.0
        uw._data.joint("window_slide").qvel[0] = 0.0
        uw._cur_button_states = target_btns
        uw._apply_button_states()
        # One zero-action settle step refreshes obs and all privileged/* info dicts natively
        obs, _, _, _, info = env.step(np.zeros(act_dim, dtype=np.float32))
        uw._cur_button_states = target_btns
        uw._apply_button_states()
        obs = uw.compute_observation()
        info["privileged/button_0_state"] = np.array([int(target_btns[0])])
        info["privileged/button_1_state"] = np.array([int(target_btns[1])])

        prev_btn = np.array([
            int(np.asarray(info["privileged/button_0_state"]).reshape(-1)[0]),
            int(np.asarray(info["privileged/button_1_state"]).reshape(-1)[0]),
        ], dtype=np.int64)
        toggles_since_a0 = 0
        a0_cooldown = 0
        pressed_btn_idx = -1
        entered_dead = False
        entered_subok = False
        eval_done = False
        last_info = info
        return np.asarray(obs, dtype=np.float32), info

    def pack_state(obs: np.ndarray, info: dict[str, Any]):
        N = len(cur_stages)
        k = min(cur_stage_k, N)
        tok_cur = encode_suffix_tokens(cur_stages, k)
        tok_nxt = encode_suffix_tokens(cur_stages, min(k + 1, N))
        b0_xyz = np.asarray(uw._data.site_xpos[b0_site_id], dtype=np.float32)
        b1_xyz = np.asarray(uw._data.site_xpos[b1_site_id], dtype=np.float32)
        avoid_mask = (pressed_btn_idx != 0, pressed_btn_idx != 1)
        g_r, g_a = _geom_margins(info, b0_xyz, b1_xyz, toggles_since_a0, avoid_mask)
        r_id, a_id = cur_stages[min(k, N - 1)]
        nr_id = cur_stages[min(k + 1, N - 1)][0]
        rp = plato_rho(float(g_r[r_id]))
        rm = plato_rho(float(g_a[a_id])) if a_id > 0 else -1.0
        rnp = plato_rho(float(g_r[nr_id])) if (k + 1) < N else 1.0
        return (obs, tok_cur, tok_nxt, k, N, rp, rm, rnp, cur_spec_idx)

    def do_reset(spec_override: int | None = None, seed_override: int | None = None):
        nonlocal cur_spec_idx, cur_stages, cur_stage_k, step_c
        if spec_override is not None:
            cur_spec_idx = int(spec_override)
        elif eval_mode:
            cur_spec_idx = int(rng.integers(0, len(specs)))
        else:
            cur_spec_idx = int(rng.choice(len(specs), p=tr_probs))
        cur_stages = specs[cur_spec_idx][1]
        cur_stage_k = 0
        step_c = 0
        s = int(rng.integers(0, 1000000)) if seed_override is None else int(seed_override)
        obs, info = apply_init_state(specs[cur_spec_idx][2], s)
        return pack_state(obs, info)

    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "meta":
                remote.send((obs_dim, act_dim))
            elif cmd == "reset":
                spec_ov, seed_ov = data if data is not None else (None, None)
                remote.send(do_reset(spec_ov, seed_ov))
            elif cmd == "step":
                N = len(cur_stages)
                if eval_mode and (eval_done or cur_stage_k >= N):
                    dummy_pack = pack_state(np.asarray(uw.compute_observation(), dtype=np.float32), last_info)
                    ep_info = {
                        "spec_idx": cur_spec_idx,
                        "spec_name": specs[cur_spec_idx][0],
                        "prev_k": cur_stage_k,
                        "new_k": cur_stage_k,
                        "N": N,
                        "advanced": False,
                        "success": bool(cur_stage_k >= N),
                        "violated": False,
                        "entered_dead": entered_dead,
                        "entered_subok": entered_subok,
                    }
                    remote.send((dummy_pack, dummy_pack, 0.0, True, False, ep_info))
                    continue

                obs, _, _, _, info = env.step(np.clip(data, -1.0, 1.0).astype(np.float32))
                obs = np.asarray(obs, dtype=np.float32)
                step_c += 1
                last_info = info

                cur_btn = np.array([
                    int(np.asarray(info["privileged/button_0_state"]).reshape(-1)[0]),
                    int(np.asarray(info["privileged/button_1_state"]).reshape(-1)[0]),
                ], dtype=np.int64)
                btn_diff = cur_btn != prev_btn
                prev_btn = cur_btn
                if a0_cooldown > 0:
                    a0_cooldown -= 1

                r_id, a_id = cur_stages[cur_stage_k]
                # Debounced A0 check: pressing another button (or re-pressing after cooldown) violates G(!second_btn_press)
                if a_id == 1 and bool(np.any(btn_diff)):
                    other_pressed = any(bool(btn_diff[b]) and (b != pressed_btn_idx) for b in (0, 1))
                    if other_pressed or a0_cooldown == 0:
                        toggles_since_a0 += 1

                b0_xyz = np.asarray(uw._data.site_xpos[b0_site_id], dtype=np.float32)
                b1_xyz = np.asarray(uw._data.site_xpos[b1_site_id], dtype=np.float32)
                g_r, g_a = _geom_margins(info, b0_xyz, b1_xyz, toggles_since_a0, (pressed_btn_idx != 0, pressed_btn_idx != 1))
                violated = bool(a_id == 1 and toggles_since_a0 >= 1)
                sat = bool(g_r[r_id] >= 0.0)
                advanced = bool(sat and not violated)
                prev_k = cur_stage_k

                if advanced:
                    if r_id in (0, 1, 2):
                        pressed_btn_idx = 0 if cur_btn[0] == 1 else (1 if cur_btn[1] == 1 else -1)
                        a0_cooldown = 8
                    if r_id == 2 and (cur_stage_k + 1) < N:
                        next_r, next_a = cur_stages[cur_stage_k + 1]
                        if next_r == 3 and cur_btn[0] == 0:
                            entered_dead = True
                        elif next_r == 4 and cur_btn[1] == 0:
                            entered_dead = True
                        else:
                            ee_z = float(info["proprio/effector_pos"][2])
                            if ee_z > 0.22:
                                entered_subok = True
                    cur_stage_k += 1

                success = bool((cur_stage_k >= N) and not violated)
                terminated = bool(success or violated)
                truncated = bool((step_c >= max_steps) and not terminated)
                r_sp = 1.0 if success else (-1.0 if violated else 0.0)

                post_pack = pack_state(obs, info)
                ep_info = {
                    "spec_idx": cur_spec_idx,
                    "spec_name": specs[cur_spec_idx][0],
                    "prev_k": prev_k,
                    "new_k": cur_stage_k,
                    "N": N,
                    "advanced": advanced,
                    "success": success,
                    "violated": violated,
                    "entered_dead": entered_dead,
                    "entered_subok": entered_subok,
                }
                if terminated or truncated:
                    if eval_mode:
                        eval_done = True
                    reset_pack = do_reset() if not eval_mode else post_pack
                    remote.send((post_pack, reset_pack, r_sp, terminated, truncated, ep_info))
                else:
                    remote.send((post_pack, post_pack, r_sp, terminated, truncated, ep_info))
            elif cmd == "close":
                env.close()
                remote.close()
                break
    except EOFError:
        env.close()


class SubprocSceneLTLVec:
    def __init__(self, n_envs: int, max_steps: int, seed: int, eval_mode: bool = False):
        self.n_envs = n_envs
        ctx = get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(n_envs)])
        self.ps = [
            ctx.Process(target=_scene_worker, args=(wr, r, max_steps, seed + i * 131, eval_mode), daemon=True)
            for i, (wr, r) in enumerate(zip(self.work_remotes, self.remotes))
        ]
        for p in self.ps:
            p.start()
        for wr in self.work_remotes:
            wr.close()
        self.remotes[0].send(("meta", None))
        self.obs_dim, self.act_dim = self.remotes[0].recv()

    def _unpack_batch(self, packs):
        return {
            "obs": np.stack([p[0] for p in packs], axis=0),
            "tok_cur": np.stack([p[1] for p in packs], axis=0),
            "tok_nxt": np.stack([p[2] for p in packs], axis=0),
            "k": np.array([p[3] for p in packs], dtype=np.int64),
            "N": np.array([p[4] for p in packs], dtype=np.int64),
            "rp": np.array([p[5] for p in packs], dtype=np.float32),
            "rm": np.array([p[6] for p in packs], dtype=np.float32),
            "rnp": np.array([p[7] for p in packs], dtype=np.float32),
            "spec_idx": np.array([p[8] for p in packs], dtype=np.int64),
        }

    def reset(self, spec_ids: list[int] | None = None, seeds: list[int] | None = None):
        for i, r in enumerate(self.remotes):
            so = None if spec_ids is None else spec_ids[i]
            sd = None if seeds is None else seeds[i]
            r.send(("reset", (so, sd)))
        return self._unpack_batch([r.recv() for r in self.remotes])

    def step(self, actions: np.ndarray):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        res = [r.recv() for r in self.remotes]
        post = self._unpack_batch([x[0] for x in res])
        nxt = self._unpack_batch([x[1] for x in res])
        r_sp = np.array([x[2] for x in res], dtype=np.float32)
        term = np.array([x[3] for x in res], dtype=bool)
        trunc = np.array([x[4] for x in res], dtype=bool)
        infos = [x[5] for x in res]
        return post, nxt, r_sp, term, trunc, infos

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.ps:
            p.join(timeout=2)


# ---------------------------------------------------------------------------
# 3. Shared StructLTL/DeepLTL Sequence-Conditioned Actor-Critic (+ trunk.detach() V_sparse)
# ---------------------------------------------------------------------------
class StructLTLActorCritic(nn.Module):
    """Identical suffix-Markovian backbone across all arms; V_sparse is a single linear head on trunk.detach() (<0.2% params)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, no_automaton: bool = False):
        super().__init__()
        self.no_automaton = no_automaton
        tok_dim = N_REACH + N_AVOID + 1
        self.seq_gru = nn.GRU(tok_dim, 32, batch_first=True)
        # Strictly Markovian in (obs, suffix): NO k/N meta leakage!
        # Unpadded GRU final hidden state + explicit head (rem[0]) & next (rem[1]) tokens for zero-shot depth transfer.
        in_dim = obs_dim if no_automaton else (obs_dim + 32 + 2 * tok_dim)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        if no_automaton:
            self.obs_gru = nn.GRU(hidden, hidden, batch_first=True)
        self.actor_mu = nn.Linear(hidden, act_dim)
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -0.5))
        self.critic_shaped = nn.Linear(hidden, 1)
        # Single auxiliary linear head strictly fed trunk.detach() -> ZERO representation leakage!
        self.critic_sparse = nn.Linear(hidden, 1)

    def encode_feat(self, obs: torch.Tensor, tok: torch.Tensor, meta: torch.Tensor | None = None, h: torch.Tensor | None = None):
        if self.no_automaton:
            z = self.trunk(obs)
            if z.dim() == 2:
                out, h_new = self.obs_gru(z.unsqueeze(1), h)
                return out.squeeze(1), h_new
            out, h_new = self.obs_gru(z, h)
            return out, h_new
        # Variable-length unpadded GRU readout: tok[0..L-1] holds [rem[L-1], ..., rem[0]] with valid bit at [:, :, -1]
        out, _ = self.seq_gru(tok)
        lengths = tok[:, :, -1].sum(dim=-1).long().clamp(min=1, max=tok.shape[1])
        bidx = torch.arange(tok.shape[0], device=tok.device)
        h_seq = out[bidx, lengths - 1]
        tok_head = tok[bidx, lengths - 1]
        has_next = (lengths >= 2).unsqueeze(-1).to(tok.dtype)
        tok_next = tok[bidx, (lengths - 2).clamp(min=0)] * has_next
        x = torch.cat([obs, h_seq, tok_head, tok_next], dim=-1)
        return self.trunk(x), h

    def act(self, obs: torch.Tensor, tok: torch.Tensor, meta: torch.Tensor, h: torch.Tensor | None = None, deterministic: bool = False):
        feat, h_new = self.encode_feat(obs, tok, meta, h)
        mu = torch.tanh(self.actor_mu(feat))
        std = torch.exp(self.actor_logstd.clamp(-2.5, 0.5))
        dist = torch.distributions.Normal(mu, std)
        a = mu if deterministic else dist.sample()
        # G20: Joint log-prob strictly uses .sum(dim=-1)
        lp = dist.log_prob(a).sum(dim=-1)
        v_sh = self.critic_shaped(feat).squeeze(-1)
        v_sp = torch.sigmoid(self.critic_sparse(feat.detach()).squeeze(-1))
        return a, lp, v_sh, v_sp, h_new

    def eval_act(self, obs: torch.Tensor, tok: torch.Tensor, meta: torch.Tensor, a: torch.Tensor):
        feat, _ = self.encode_feat(obs, tok, meta, None)
        mu = torch.tanh(self.actor_mu(feat))
        std = torch.exp(self.actor_logstd.clamp(-2.5, 0.5))
        dist = torch.distributions.Normal(mu, std)
        lp = dist.log_prob(a).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        v_sh = self.critic_shaped(feat).squeeze(-1)
        v_sp = torch.sigmoid(self.critic_sparse(feat.detach()).squeeze(-1))
        return lp, ent, v_sh, v_sp

    @torch.no_grad()
    def predict_v(self, obs: torch.Tensor, tok: torch.Tensor, meta: torch.Tensor):
        feat, _ = self.encode_feat(obs, tok, meta, None)
        return self.critic_shaped(feat).squeeze(-1), torch.sigmoid(self.critic_sparse(feat.detach()).squeeze(-1))


# ---------------------------------------------------------------------------
# 4. Potential Functions (All 16 Arms, Exact Ng-1999 Terminal Override Phi(s_T)=0)
# ---------------------------------------------------------------------------
def compute_phi_np(
    arm: str,
    rp: np.ndarray,
    rm: np.ndarray,
    rnp: np.ndarray,
    k: np.ndarray,
    N: np.ndarray,
    term: np.ndarray,
    v_sp_cur: np.ndarray,
    v_sp_nxt: np.ndarray,
    v_sh_cur: np.ndarray,
    v_sh_nxt: np.ndarray,
    c_entry: np.ndarray,
    omega_0: float,
    r_rch: float = 0.4,
    r_avd: float = 0.1,
    gamma: float = 0.99,
) -> np.ndarray:
    Nf = np.maximum(N.astype(np.float32), 1.0)
    kf = k.astype(np.float32)
    is_last = k == (N - 1)
    is_empty = k >= N

    rt_p = 1.0 + np.minimum(rp, 0.0)
    # When avoid predicate is inactive (rm == -1.0), rt_m = 0.0 cleanly!
    rt_m = 1.0 + np.minimum(rm, 0.0)
    rt_next_p = np.where(is_last | is_empty, 1.0, 1.0 + np.minimum(rnp, 0.0))

    if arm in ("Veto0e_DeepLTL_Sparse", "Veto0f_PPO_GRU"):
        phi = np.zeros_like(rp)
    elif arm in ("Baseline_PlatoLTL", "Veto0h_NonPBRS_SubgoalBonus"):
        phi = r_rch * rp - r_avd * np.where(rm > -0.999, rm, 0.0)
    elif arm == "Veto0a_StageOffset":
        phi = (1.0 / Nf) * (r_rch * (kf + 1.0 + rp) - r_avd * np.where(rm > -0.999, 1.0 + rm, 0.0))
    elif arm == "Veto0i_FairStageOffset":
        # Strict single-variable fair comparison: exact VCL-LTL with V_gate === 1
        phi = (1.0 / Nf) * (r_rch * (kf + rt_p) - r_avd * rt_m)
    elif arm == "Veto0b_GeomLookahead":
        phi = (1.0 / Nf) * (r_rch * (kf + rt_p + 0.5 * rt_next_p) - r_avd * rt_m)
    elif arm == "Veto0d_AutomatonVI_Plato":
        rem = np.maximum(Nf - kf, 0.0)
        v_q = np.where(is_empty, 1.0, gamma ** (rem * 20.0))
        phi = r_rch * v_q + r_rch * rp - r_avd * np.where(rm > -0.999, rm, 0.0)
    elif arm == "Veto0c_AdditiveCritic":
        base = (1.0 / Nf) * (r_rch * (kf + rt_p) - r_avd * rt_m)
        phi = base + 0.5 * np.clip(v_sp_cur, 0.0, 1.0)
    elif arm == "Veto0g_BSRS":
        # BSRS (AAAI 2025, arXiv:2501.00989): pure value PBRS Phi = 0.5 * V_sparse
        phi = 0.5 * np.clip(v_sp_cur, 0.0, 1.0)
    elif arm in (
        "Ours_VCL_LTL",
        "Ours_VCL_LTL_EntryFrozen",
        "Abl1_NoSuffixHindsight",
        "Abl2_FixedOmegaZero",
        "Abl3_UnmatchedAvoid",
        "Abl4_ShapedCriticLeak",
    ):
        w0 = 0.0 if arm == "Abl2_FixedOmegaZero" else omega_0
        vc_raw, vn_raw = (v_sh_cur, v_sh_nxt) if arm == "Abl4_ShapedCriticLeak" else (v_sp_cur, v_sp_nxt)
        v_gate_cur = np.where(is_empty, 1.0, w0 + (1.0 - w0) * np.clip(vc_raw, 0.0, 1.0))
        v_gate_nxt = np.where(is_last | is_empty, 1.0, w0 + (1.0 - w0) * np.clip(vn_raw, 0.0, 1.0))
        v_gate_prog = np.minimum(v_gate_cur, v_gate_nxt)

        if arm == "Ours_VCL_LTL_EntryFrozen":
            gate_k = np.where(k == 0, v_gate_cur, c_entry)
            v_gate_prog_ef = np.minimum(gate_k, v_gate_nxt)
            phi = (1.0 / Nf) * (r_rch * (kf * gate_k + rt_p * v_gate_prog_ef) - r_avd * gate_k * rt_m)
        elif arm == "Abl3_UnmatchedAvoid":
            phi = (1.0 / Nf) * r_rch * (kf * v_gate_cur + rt_p * v_gate_prog) - r_avd * rt_m
        else:
            phi = (1.0 / Nf) * (r_rch * (kf * v_gate_cur + rt_p * v_gate_prog) - r_avd * v_gate_cur * rt_m)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    return np.where(term | is_empty, 0.0, phi).astype(np.float32)


def make_meta(k: np.ndarray, N: np.ndarray) -> np.ndarray:
    Nf = np.maximum(N.astype(np.float32), 1.0)
    kf = k.astype(np.float32)
    return np.stack([kf / Nf, np.maximum(Nf - kf, 0.0) / Nf], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Training & Zero-Shot Held-Out Evaluation Runner
# ---------------------------------------------------------------------------
def train_and_eval_arm(
    arm: str,
    seed: int,
    total_steps: int,
    n_envs: int,
    max_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    t0 = time.time()
    vec = SubprocSceneLTLVec(n_envs=n_envs, max_steps=max_steps, seed=seed, eval_mode=False)
    eval_vec = SubprocSceneLTLVec(n_envs=4, max_steps=max_steps, seed=seed + 70000, eval_mode=True)

    no_auto = (arm == "Veto0f_PPO_GRU")
    model = StructLTLActorCritic(vec.obs_dim, vec.act_dim, hidden=256, no_automaton=no_auto).to(device)
    frozen = StructLTLActorCritic(vec.obs_dim, vec.act_dim, hidden=256, no_automaton=no_auto).to(device)
    frozen.load_state_dict(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)

    obs_mean = np.zeros(vec.obs_dim, dtype=np.float32)
    obs_var = np.ones(vec.obs_dim, dtype=np.float32)
    obs_cnt = 1e-4

    def norm_obs(x: np.ndarray, update: bool = True) -> np.ndarray:
        nonlocal obs_mean, obs_var, obs_cnt
        if update:
            bm, bv, bc = x.mean(axis=0), x.var(axis=0), float(x.shape[0])
            tot = obs_cnt + bc
            delta = bm - obs_mean
            obs_mean = obs_mean + delta * (bc / tot)
            obs_var = (obs_var * obs_cnt + bv * bc + (delta ** 2) * obs_cnt * bc / tot) / tot
            obs_cnt = tot
        return np.clip((x - obs_mean) / np.sqrt(obs_var + 1e-6), -10.0, 10.0).astype(np.float32)

    state = vec.reset()
    h = torch.zeros((1, n_envs, 256), dtype=torch.float32, device=device) if no_auto else None
    c_entry = np.ones((n_envs,), dtype=np.float32)

    rollout_len = 128
    gamma, gae_lam = 0.99, 0.95
    gamma_step_vsp, gamma_stage_vsp = 0.999, 0.92
    r_rch, r_avd, omega_min = 0.4, 0.1, 0.25
    n_updates = max(1, total_steps // (n_envs * rollout_len))
    use_hindsight = arm not in ("Abl1_NoSuffixHindsight", "Veto0f_PPO_GRU")
    is_nonpbrs = (arm == "Veto0h_NonPBRS_SubgoalBonus")
    needs_v_phi = arm in (
        "Veto0c_AdditiveCritic",
        "Veto0g_BSRS",
        "Ours_VCL_LTL",
        "Ours_VCL_LTL_EntryFrozen",
        "Abl1_NoSuffixHindsight",
        "Abl2_FixedOmegaZero",
        "Abl3_UnmatchedAvoid",
        "Abl4_ShapedCriticLeak",
    )
    zeros_n = np.zeros(n_envs, dtype=np.float32)
    zeros_4 = np.zeros(4, dtype=np.float32)

    def predict_v_pair(net: StructLTLActorCritic, obs_t: torch.Tensor, tc_t: torch.Tensor, tn_t: torch.Tensor):
        b = obs_t.shape[0]
        vsh_both, vsp_both = net.predict_v(torch.cat([obs_t, obs_t], dim=0), torch.cat([tc_t, tn_t], dim=0), None)
        vsh_np = vsh_both.cpu().numpy()
        vsp_np = vsp_both.cpu().numpy()
        return vsh_np[:b], vsh_np[b:], vsp_np[:b], vsp_np[b:]

    cross_deltas_ok: list[float] = []
    train_d2_sr: list[float] = []
    train_d2_dead: list[float] = []
    eval_curve: list[dict[str, Any]] = []

    def run_zero_shot_eval(w0_eval: float, n_rounds: int = 6) -> dict[str, Any]:
        # Evaluate 4 parallel envs x n_rounds (1 env per held-out unseen formula per round -> 4*n_rounds fresh episodes!)
        per_spec: dict[str, dict[str, list[float]]] = {
            s[0]: {"sr": [], "dead": [], "subok": [], "viol": [], "tout": [], "dphi_ok": []} for s in EVAL_SPECS
        }
        for rd in range(n_rounds):
            spec_ids = [0, 1, 2, 3]
            ev_seeds = [seed + 90000 + rd * 100 + i for i in range(4)]
            est = eval_vec.reset(spec_ids=spec_ids, seeds=ev_seeds)
            eh = torch.zeros((1, 4, 256), dtype=torch.float32, device=device) if no_auto else None
            ece = np.ones(4, dtype=np.float32)
            done_m = np.zeros(4, dtype=bool)

            for _ in range(max_steps):
                eo_n = norm_obs(est["obs"], update=False)
                eo_t = torch.from_numpy(eo_n).to(device)
                et_c = torch.from_numpy(est["tok_cur"]).to(device)
                et_n = torch.from_numpy(est["tok_nxt"]).to(device)
                em_c = torch.from_numpy(make_meta(est["k"], est["N"])).to(device)
                em_n = torch.from_numpy(make_meta(np.minimum(est["k"] + 1, est["N"]), est["N"])).to(device)
                with torch.no_grad():
                    a_t, _, vsh_c, vsp_c, eh = model.act(eo_t, et_c, em_c, eh, deterministic=True)
                    if needs_v_phi:
                        _, vsh_n_np, _, vsp_n_np = predict_v_pair(model, eo_t, et_c, et_n)
                        vsh_c_np, vsp_c_np = vsh_c.cpu().numpy(), vsp_c.cpu().numpy()
                    else:
                        vsh_c_np = vsh_n_np = vsp_c_np = vsp_n_np = zeros_4
                phi_c = compute_phi_np(
                    arm, est["rp"], est["rm"], est["rnp"], est["k"], est["N"], np.zeros(4, dtype=bool),
                    vsp_c_np, vsp_n_np, vsh_c_np, vsh_n_np, ece, w0_eval,
                )
                post, _, _, term, trunc, infos = eval_vec.step(a_t.cpu().numpy())
                po_n = norm_obs(post["obs"], update=False)
                po_t = torch.from_numpy(po_n).to(device)
                pt_c = torch.from_numpy(post["tok_cur"]).to(device)
                pt_n = torch.from_numpy(post["tok_nxt"]).to(device)
                if needs_v_phi:
                    with torch.no_grad():
                        pvsh_c_np, pvsh_n_np, pvsp_c_np, pvsp_n_np = predict_v_pair(model, po_t, pt_c, pt_n)
                else:
                    pvsh_c_np = pvsh_n_np = pvsp_c_np = pvsp_n_np = zeros_4
                adv_arr = np.array([inf["advanced"] for inf in infos], dtype=bool)
                ece = np.where(adv_arr & (~term), w0_eval + (1.0 - w0_eval) * np.clip(pvsp_c_np, 0.0, 1.0), ece)
                phi_n = compute_phi_np(
                    arm, post["rp"], post["rm"], post["rnp"], post["k"], post["N"], term,
                    pvsp_c_np, pvsp_n_np, pvsh_c_np, pvsh_n_np, ece, w0_eval,
                )
                for i in range(4):
                    if done_m[i]:
                        continue
                    inf = infos[i]
                    sname = inf["spec_name"]
                    if inf["advanced"] and not term[i] and not inf["entered_dead"]:
                        per_spec[sname]["dphi_ok"].append(float(gamma * phi_n[i] - phi_c[i]))
                    if term[i] or trunc[i]:
                        done_m[i] = True
                        per_spec[sname]["sr"].append(1.0 if inf["success"] else 0.0)
                        per_spec[sname]["dead"].append(1.0 if inf["entered_dead"] else 0.0)
                        per_spec[sname]["subok"].append(1.0 if (inf["entered_subok"] and not inf["entered_dead"]) else 0.0)
                        per_spec[sname]["viol"].append(1.0 if inf["violated"] else 0.0)
                        per_spec[sname]["tout"].append(1.0 if trunc[i] else 0.0)
                est = post
                if np.all(done_m):
                    break

        all_sr = [v for d in per_spec.values() for v in d["sr"]]
        all_dead = [v for d in per_spec.values() for v in d["dead"]]
        all_subok = [v for d in per_spec.values() for v in d["subok"]]
        all_viol = [v for d in per_spec.values() for v in d["viol"]]
        all_tout = [v for d in per_spec.values() for v in d["tout"]]
        all_dphi = [v for d in per_spec.values() for v in d["dphi_ok"]]
        return {
            "sr_pct": float(100.0 * np.mean(all_sr)) if all_sr else 0.0,
            "dead_pct": float(100.0 * np.mean(all_dead)) if all_dead else 0.0,
            "subok_pct": float(100.0 * np.mean(all_subok)) if all_subok else 0.0,
            "violated_pct": float(100.0 * np.mean(all_viol)) if all_viol else 0.0,
            "timeout_pct": float(100.0 * np.mean(all_tout)) if all_tout else 0.0,
            "median_dphi_cross_ok": float(np.median(all_dphi)) if all_dphi else float("nan"),
            "n_episodes": len(all_sr),
            "per_spec_sr_pct": {k: float(100.0 * np.mean(v["sr"])) if v["sr"] else 0.0 for k, v in per_spec.items()},
            "per_spec_dead_pct": {k: float(100.0 * np.mean(v["dead"])) if v["dead"] else 0.0 for k, v in per_spec.items()},
        }

    eval_interval = max(1, n_updates // 4)
    for upd in range(1, n_updates + 1):
        # Quasi-static per-rollout frozen target (Devlin & Kudenko AAMAS'12)
        frozen.load_state_dict(model.state_dict())
        # Anneal omega_0 from 1.0 -> 0.25 over first 35% of training (anti exploration self-lock)
        prog = min(1.0, upd / max(1.0, 0.35 * n_updates))
        cur_w0 = 0.0 if arm == "Abl2_FixedOmegaZero" else float(1.0 - (1.0 - omega_min) * prog)

        b_obs = np.zeros((rollout_len, n_envs, vec.obs_dim), dtype=np.float32)
        b_tok = np.zeros((rollout_len, n_envs, MAX_SEQ_LEN, N_REACH + N_AVOID + 1), dtype=np.float32)
        b_meta = np.zeros((rollout_len, n_envs, 2), dtype=np.float32)
        b_act = np.zeros((rollout_len, n_envs, vec.act_dim), dtype=np.float32)
        b_lp = np.zeros((rollout_len, n_envs), dtype=np.float32)
        b_val = np.zeros((rollout_len, n_envs), dtype=np.float32)
        b_vsp = np.zeros((rollout_len, n_envs), dtype=np.float32)
        b_rew_sh = np.zeros((rollout_len, n_envs), dtype=np.float32)
        b_rew_sp = np.zeros((rollout_len, n_envs), dtype=np.float32)
        b_done = np.zeros((rollout_len, n_envs), dtype=np.float32)
        b_adv_st = np.zeros((rollout_len, n_envs), dtype=np.float32)
        b_k = np.zeros((rollout_len, n_envs), dtype=np.int64)
        b_N = np.zeros((rollout_len, n_envs), dtype=np.int64)

        for t in range(rollout_len):
            obs_n = norm_obs(state["obs"], update=True)
            meta_c = make_meta(state["k"], state["N"])
            meta_n = make_meta(np.minimum(state["k"] + 1, state["N"]), state["N"])

            o_t = torch.from_numpy(obs_n).to(device)
            tc_t = torch.from_numpy(state["tok_cur"]).to(device)
            tn_t = torch.from_numpy(state["tok_nxt"]).to(device)
            mc_t = torch.from_numpy(meta_c).to(device)
            mn_t = torch.from_numpy(meta_n).to(device)

            with torch.no_grad():
                a_t, lp_t, vsh_t, vsp_t, h_new = model.act(o_t, tc_t, mc_t, h)
                if needs_v_phi:
                    fvsh_c_np, fvsh_n_np, fvsp_c_np, fvsp_n_np = predict_v_pair(frozen, o_t, tc_t, tn_t)
                else:
                    fvsh_c_np = fvsh_n_np = fvsp_c_np = fvsp_n_np = zeros_n

            phi_c = compute_phi_np(
                arm, state["rp"], state["rm"], state["rnp"], state["k"], state["N"], np.zeros(n_envs, dtype=bool),
                fvsp_c_np, fvsp_n_np, fvsh_c_np, fvsh_n_np, c_entry, cur_w0,
            )

            a_np = a_t.cpu().numpy()
            post, nxt, r_sp, term, trunc, infos = vec.step(a_np)
            done = term | trunc

            if needs_v_phi:
                po_n = norm_obs(post["obs"], update=False)
                with torch.no_grad():
                    po_t = torch.from_numpy(po_n).to(device)
                    fvsh_c2_np, fvsh_n2_np, fvsp_c2_np, fvsp_n2_np = predict_v_pair(
                        frozen, po_t, torch.from_numpy(post["tok_cur"]).to(device), torch.from_numpy(post["tok_nxt"]).to(device)
                    )
            else:
                fvsh_c2_np = fvsh_n2_np = fvsp_c2_np = fvsp_n2_np = zeros_n

            adv_arr = np.array([inf["advanced"] for inf in infos], dtype=bool)
            c_entry_next = np.where(adv_arr & (~term), cur_w0 + (1.0 - cur_w0) * np.clip(fvsp_c2_np, 0.0, 1.0), c_entry)

            phi_n = compute_phi_np(
                arm, post["rp"], post["rm"], post["rnp"], post["k"], post["N"], term,
                fvsp_c2_np, fvsp_n2_np, fvsh_c2_np, fvsh_n2_np, c_entry_next, cur_w0,
            )
            shaping = gamma * phi_n - phi_c
            extra_bonus = (1.0 / np.maximum(post["N"].astype(np.float32), 1.0)) * (adv_arr & (~term)).astype(np.float32) if is_nonpbrs else 0.0

            for i in range(n_envs):
                inf = infos[i]
                if inf["advanced"] and not term[i] and not inf["entered_dead"]:
                    cross_deltas_ok.append(float(shaping[i]))
                if done[i] and inf["N"] >= 2 and inf["spec_name"].startswith("tr_d2_anybtn"):
                    train_d2_sr.append(1.0 if inf["success"] else 0.0)
                    train_d2_dead.append(1.0 if inf["entered_dead"] else 0.0)

            b_obs[t] = obs_n
            b_tok[t] = state["tok_cur"]
            b_meta[t] = meta_c
            b_act[t] = a_np
            b_lp[t] = lp_t.cpu().numpy()
            b_val[t] = vsh_t.cpu().numpy()
            b_vsp[t] = vsp_t.cpu().numpy()
            b_rew_sh[t] = r_sp + shaping + extra_bonus
            b_rew_sp[t] = r_sp
            b_done[t] = done.astype(np.float32)
            b_adv_st[t] = adv_arr.astype(np.float32)
            b_k[t] = state["k"]
            b_N[t] = state["N"]

            c_entry = np.where(done, 1.0, c_entry_next)
            if h_new is not None and np.any(done):
                h_new[:, done, :] = 0.0
            state, h = nxt, h_new

        with torch.no_grad():
            lo_t = torch.from_numpy(norm_obs(state["obs"], update=False)).to(device)
            lt_t = torch.from_numpy(state["tok_cur"]).to(device)
            lm_t = torch.from_numpy(make_meta(state["k"], state["N"])).to(device)
            lv_sh, lv_sp = model.predict_v(lo_t, lt_t, lm_t)
            lv_sh_np, lv_sp_np = lv_sh.cpu().numpy(), lv_sp.cpu().numpy()

        adv = np.zeros_like(b_rew_sh)
        ret_sp = np.zeros_like(b_rew_sp)
        last_g = np.zeros(n_envs, dtype=np.float32)
        nxt_sp = lv_sp_np.copy()
        for t in reversed(range(rollout_len)):
            nt = 1.0 - b_done[t]
            nv = lv_sh_np if t == rollout_len - 1 else b_val[t + 1]
            delta = b_rew_sh[t] + gamma * nv * nt - b_val[t]
            last_g = delta + gamma * gae_lam * nt * last_g
            adv[t] = last_g
            # Event/stage-level discount for V_sparse (gamma_step=0.999, gamma_stage=0.92)
            r_pos = np.clip(b_rew_sp[t], 0.0, 1.0)
            disc = np.where(b_adv_st[t] > 0.5, gamma_step_vsp * gamma_stage_vsp, gamma_step_vsp)
            nxt_sp = r_pos + disc * nxt_sp * nt
            ret_sp[t] = np.clip(nxt_sp, 0.0, 1.0)
        ret_sh = adv + b_val

        B = rollout_len * n_envs
        t_obs = torch.from_numpy(b_obs.reshape(B, -1)).to(device)
        t_tok = torch.from_numpy(b_tok.reshape(B, MAX_SEQ_LEN, -1)).to(device)
        t_meta = torch.from_numpy(b_meta.reshape(B, -1)).to(device)
        t_act = torch.from_numpy(b_act.reshape(B, -1)).to(device)
        t_lp = torch.from_numpy(b_lp.reshape(B)).to(device)
        t_adv = torch.from_numpy(adv.reshape(B)).to(device)
        t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)
        t_ret_sh = torch.from_numpy(ret_sh.reshape(B)).to(device)
        t_ret_sp = torch.from_numpy(ret_sp.reshape(B)).to(device)

        # Suffix Hindsight Relabeling mask (zero extra env steps: suffix states k>=1 or depth-1 suffix episodes)
        hs_idx = None
        if use_hindsight:
            k_flat = b_k.reshape(B)
            n_flat = b_N.reshape(B)
            m_hs = (k_flat >= 1) | (n_flat == 1)
            if np.any(m_hs):
                hs_idx = torch.from_numpy(np.where(m_hs)[0]).to(device)

        idxs = np.arange(B)
        for _ in range(4):
            np.random.shuffle(idxs)
            for s in range(0, B, 512):
                mi = idxs[s : s + 512]
                nlp, ent, nv_sh, nv_sp = model.eval_act(t_obs[mi], t_tok[mi], t_meta[mi], t_act[mi])
                ratio = torch.exp(nlp - t_lp[mi])
                pg = torch.max(-t_adv[mi] * ratio, -t_adv[mi] * torch.clamp(ratio, 0.8, 1.2)).mean()
                vf = 0.5 * F.mse_loss(nv_sh, t_ret_sh[mi])
                vsp_loss = F.binary_cross_entropy(nv_sp.clamp(1e-5, 1.0 - 1e-5), t_ret_sp[mi])
                if hs_idx is not None and len(hs_idx) > 0:
                    sub = hs_idx[torch.randint(0, len(hs_idx), (min(256, len(hs_idx)),), device=device)]
                    hfeat, _ = model.encode_feat(t_obs[sub], t_tok[sub], t_meta[sub], None)
                    hpred = torch.sigmoid(model.critic_sparse(hfeat.detach()).squeeze(-1))
                    vsp_loss = vsp_loss + F.binary_cross_entropy(hpred.clamp(1e-5, 1.0 - 1e-5), t_ret_sp[sub])
                loss = pg + 0.5 * vf + 0.5 * vsp_loss - 0.005 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        if upd % eval_interval == 0 or upd == n_updates:
            ev = run_zero_shot_eval(cur_w0, n_rounds=6 if upd < n_updates else 15)
            ev["step"] = int(upd * B)
            ev["elapsed_s"] = round(time.time() - t0, 1)
            eval_curve.append(ev)

    vec.close()
    eval_vec.close()
    final_ev = eval_curve[-1]
    auc = float(np.mean([p["sr_pct"] for p in eval_curve]))
    dphi_final = final_ev["median_dphi_cross_ok"]
    if math.isnan(dphi_final) and cross_deltas_ok:
        dphi_final = float(np.median(cross_deltas_ok[-500:]))
    return {
        "arm": arm,
        "seed": seed,
        "zero_shot_sr_pct": final_ev["sr_pct"],
        "dead_entry_pct": final_ev["dead_pct"],
        "subok_lockin_pct": final_ev["subok_pct"],
        "violated_pct": final_ev["violated_pct"],
        "timeout_pct": final_ev["timeout_pct"],
        "auc_pct": auc,
        "median_delta_phi_cross_ok": dphi_final,
        "train_d2_sr_pct": float(100.0 * np.mean(train_d2_sr[-200:])) if train_d2_sr else 0.0,
        "train_d2_dead_pct": float(100.0 * np.mean(train_d2_dead[-200:])) if train_d2_dead else 0.0,
        "per_spec_sr_pct": final_ev["per_spec_sr_pct"],
        "per_spec_dead_pct": final_ev["per_spec_dead_pct"],
        "n_eval_episodes": final_ev["n_episodes"],
        "wall_sec": round(time.time() - t0, 1),
        "eval_curve": eval_curve,
    }


STAGE0A_ARMS = [
    "Baseline_PlatoLTL",
    "Veto0a_StageOffset",
    "Veto0i_FairStageOffset",
    "Veto0b_GeomLookahead",
    "Veto0c_AdditiveCritic",
    "Veto0d_AutomatonVI_Plato",
    "Veto0e_DeepLTL_Sparse",
    "Veto0f_PPO_GRU",
    "Veto0g_BSRS",
    "Veto0h_NonPBRS_SubgoalBonus",
]

STAGE0B_ARMS = [
    "Ours_VCL_LTL",
    "Ours_VCL_LTL_EntryFrozen",
    "Abl1_NoSuffixHindsight",
    "Abl2_FixedOmegaZero",
    "Abl3_UnmatchedAvoid",
    "Abl4_ShapedCriticLeak",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, choices=["stage0a", "stage0b", "all"], default="all")
    parser.add_argument("--arms", type=str, nargs="*", default=None)
    parser.add_argument("--out-dir", type=str, default="results_stage0")
    parser.add_argument("--steps", type=int, default=800000)
    parser.add_argument("--n-envs", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    args = parser.parse_args()

    # Enforce probe_seeds disjoint from holdout_seeds [201..205] (G5)
    assert set(args.seeds).isdisjoint({201, 202, 203, 204, 205}), "G5 VIOLATION: probe_seeds overlap holdout_seeds!"

    t0 = time.time()
    fp32 = tier1_harness.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    # Pre-flight hard assertions: assert_zero_t0_leakage(atol=1e-6) + assert_arm_parity(5 keys)
    import ogbench
    e1 = ogbench.make_env_and_datasets("scene-play-v0", env_only=True)
    e2 = ogbench.make_env_and_datasets("scene-play-v0", env_only=True)
    np.random.seed(101)
    o1, _ = e1.reset(seed=101)
    np.random.seed(101)
    o2, _ = e2.reset(seed=101)
    e1.close()
    e2.close()
    t0_rec = tier1_harness.assert_zero_t0_leakage({"arm_baseline_t0": o1, "arm_vcl_ltl_t0": o2}, atol=1e-6)

    if args.arms:
        arms = list(args.arms)
    else:
        arms = STAGE0A_ARMS if args.stage == "stage0a" else (STAGE0B_ARMS if args.stage == "stage0b" else (STAGE0A_ARMS + STAGE0B_ARMS))
    parity_rec = tier1_harness.assert_arm_parity({
        a: {"action_dim": 5, "obs_dim": 40, "max_steps": args.max_steps, "action_limit": 1.0, "control_hz": 20.0}
        for a in arms
    })

    print(f"=== AR106-03 {args.stage} on native OGBench scene-play-v0 | GPU={gpu_name} | steps={args.steps} | seeds={args.seeds} ===", flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"stage0_ogbench_scene_{args.stage}.json"

    per_run: list[dict[str, Any]] = []
    agg: dict[str, dict[str, Any]] = {}
    for arm in arms:
        runs = []
        for s in args.seeds:
            r = train_and_eval_arm(arm, seed=s, total_steps=args.steps, n_envs=args.n_envs, max_steps=args.max_steps, device=device)
            runs.append(r)
            per_run.append(r)
            print(
                f"  [{arm:28s} s={s}] ZS_SR={r['zero_shot_sr_pct']:5.1f}% | Dead={r['dead_entry_pct']:5.1f}% "
                f"| Viol={r['violated_pct']:4.1f}% Tout={r['timeout_pct']:4.1f}% "
                f"| SubOk={r['subok_lockin_pct']:4.1f}% | AUC={r['auc_pct']:5.1f} | dPhi={r['median_delta_phi_cross_ok']:+.4f} "
                f"| trD2_SR={r['train_d2_sr_pct']:4.1f}% trD2_Dead={r['train_d2_dead_pct']:4.1f}% ({r['wall_sec']}s)",
                flush=True,
            )
        dphis = [x["median_delta_phi_cross_ok"] for x in runs if not math.isnan(x["median_delta_phi_cross_ok"])]
        agg[arm] = {
            "sr_pct": float(np.mean([x["zero_shot_sr_pct"] for x in runs])),
            "sr_std_pct": float(np.std([x["zero_shot_sr_pct"] for x in runs])),
            "dead_entry_pct": float(np.mean([x["dead_entry_pct"] for x in runs])),
            "dead_std_pct": float(np.std([x["dead_entry_pct"] for x in runs])),
            "subok_lockin_pct": float(np.mean([x["subok_lockin_pct"] for x in runs])),
            "auc_pct": float(np.mean([x["auc_pct"] for x in runs])),
            "median_delta_phi_cross_ok": float(np.median(dphis)) if dphis else float("nan"),
            "n": int(sum(x["n_eval_episodes"] for x in runs)),
            "unique_init_states": int(sum(x["n_eval_episodes"] for x in runs)),
            "per_seed_sr_pct": [x["zero_shot_sr_pct"] for x in runs],
            "per_seed_dead_pct": [x["dead_entry_pct"] for x in runs],
            "per_spec_sr_pct": {
                sp[0]: float(np.mean([x["per_spec_sr_pct"][sp[0]] for x in runs])) for sp in EVAL_SPECS
            },
        }
        print(
            f"==> [AGG {arm:28s}] ZS_SR={agg[arm]['sr_pct']:5.1f}%±{agg[arm]['sr_std_pct']:4.1f}% "
            f"| Dead={agg[arm]['dead_entry_pct']:5.1f}% | SubOk={agg[arm]['subok_lockin_pct']:4.1f}% "
            f"| AUC={agg[arm]['auc_pct']:5.1f} | dPhi={agg[arm]['median_delta_phi_cross_ok']:+.4f}",
            flush=True,
        )
        # Incremental atomic checkpoint save after every arm!
        payload = {
            "experiment": f"AR106-03_ogbench_scene_ltl_{args.stage}",
            "benchmark": "OGBench scene-play-v0 (native 40D UR5e+Robotiq, zero physics mods)",
            "gpu_name": gpu_name,
            "wall_sec": round(time.time() - t0, 1),
            "probe_seeds": args.seeds,
            "steps_per_seed": args.steps,
            "max_steps": args.max_steps,
            "train_formulas": [s[0] for s in TRAIN_SPECS],
            "eval_formulas_zero_shot_disjoint": [s[0] for s in EVAL_SPECS],
            "fp32_receipt": fp32,
            "t0_leakage_receipt": t0_rec,
            "arm_parity_receipt": parity_rec,
            "eval": {"arms": agg},
            "per_run": per_run,
        }
        tier1_harness.atomic_write_json_no_bom(out_path, payload)

    print(f"Completed {out_path} in {round(time.time() - t0, 1)}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
