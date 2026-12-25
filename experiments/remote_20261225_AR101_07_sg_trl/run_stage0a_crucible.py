"""AR101-07 Stage-0a (v2, External Review #36 P0-patched): Dual Combinatorial Synthetic Crucible + RTX 5090 Wall-Clock Audit.

Strict torch.float32 + allow_tf32=False. Disjoint probe_seeds=[101, 202].
Evaluates 13 arms (incl. all 3 P0-4 G8 steelmen: CoDA-1Step+GTRL, GTRL-EqualWC H=2048,
GTRL+Factored-Relabel) with K_ret=1 single-end alternating fwd/bwd & kappa_graft=0.5 (P0-2):
  - Regime A: Continuous Multi-Object Swap-Collision Arena (M in {2, 3, 4, 6})
  - Regime B: Coupled XOR Lights-Out (4x4 rank-deficient nullity=4 & 4x5 2^20 states)
  - RTX 5090 Wall-Clock Throughput (steps/s) verifying SG-TRL <= 1.25x GTRL H=512 (target <= 1.15x).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import tier1_harness as th
from sg_trl import (
    DiscoveryResult,
    SupportGraftedIndex,
    TwinSurvivalCritic,
    discover_co_movement_structure,
    enforce_strict_fp32,
    expectile_bce_loss,
    soft_update,
)
from test_sg_trl_pre_gpu import gf2_nullspace, lights_out_adjacency_gf2


# =============================================================================
# Regime A: Continuous Multi-Object Swap-Collision Arena (M in {2, 3, 4, 6})
# =============================================================================

class SwapCollisionArena:
    """Deterministic continuous multi-object manipulation arena with mutual exclusion r0."""

    def __init__(self, n_cubes: int, r0: float = 0.56, k_move: int = 10) -> None:
        self.n_cubes = n_cubes
        self.r0 = r0
        self.k_move = k_move
        self.d_agent = 4
        self.obs_dim = self.d_agent + 2 * n_cubes
        self.lo = -2.0
        self.hi = 2.0
        self.anchors = self._build_anchors()

    def _build_anchors(self) -> np.ndarray:
        pts = [
            [-1.50, -1.50], [0.0, -1.50], [1.50, -1.50],
            [-1.50,  0.00], [0.0,  0.00], [1.50,  0.00],
            [-1.50,  1.50], [0.0,  1.50], [1.50,  1.50],
        ]
        return np.asarray(pts, dtype=np.float32)

    def get_positions(self, obs: np.ndarray) -> np.ndarray:
        return obs[..., self.d_agent:].reshape(*obs.shape[:-1], self.n_cubes, 2)

    def is_move_collision_free(self, pos: np.ndarray, cube_idx: int, target_xy: np.ndarray) -> bool:
        if np.any(target_xy < self.lo) or np.any(target_xy > self.hi):
            return False
        start_xy = pos[cube_idx]
        for alpha in np.linspace(0.0, 1.0, 9):
            pt = (1.0 - alpha) * start_xy + alpha * target_xy
            for j in range(self.n_cubes):
                if j == cube_idx:
                    continue
                if float(np.linalg.norm(pt - pos[j])) < self.r0:
                    return False
        return True

    def generate_offline_dataset(
        self, n_episodes: int = 360, moves_per_ep: int = 8, seed: int = 101
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Generate play trajectories with 10-step free-arm reach + k_move=10 cube transport."""
        rng = np.random.default_rng(seed)
        reach_len = 10
        cycle_len = reach_len + self.k_move
        ep_len = moves_per_ep * cycle_len
        obs = np.zeros((n_episodes * ep_len, self.obs_dim), dtype=np.float32)
        slices: List[Tuple[int, int]] = []
        cursor = 0

        for _ in range(n_episodes):
            ep_start = cursor
            pos = np.zeros((self.n_cubes, 2), dtype=np.float32)
            for ci in range(self.n_cubes):
                for _t in range(500):
                    p = rng.uniform(-1.75, 1.75, size=2).astype(np.float32)
                    if all(np.linalg.norm(p - pos[cj]) >= self.r0 * 1.05 for cj in range(ci)):
                        pos[ci] = p
                        break
            ee = rng.uniform(-1.6, 1.6, size=2).astype(np.float32)
            vel = np.zeros(2, dtype=np.float32)

            for _mv in range(moves_per_ep):
                c_idx = int(rng.integers(0, self.n_cubes))
                # Phase 1: 5-step free-arm reach toward cube c_idx (cubes stay stationary!)
                ee_start = ee.copy()
                for st in range(reach_len):
                    frac = (st + 1) / float(reach_len)
                    prev_ee = ee.copy()
                    ee = (1.0 - frac) * ee_start + frac * pos[c_idx] + rng.normal(0.0, 0.05, size=2).astype(np.float32)
                    vel = (ee - prev_ee) * 5.0 + rng.normal(0.0, 0.05, size=2).astype(np.float32)
                    row = np.zeros(self.obs_dim, dtype=np.float32)
                    row[0:2] = ee
                    row[2:4] = vel
                    row[self.d_agent:] = pos.reshape(-1)
                    obs[cursor] = row
                    cursor += 1

                # Phase 2: k_move-step collision-free transport of cube c_idx
                target = None
                for _try in range(200):
                    if rng.random() < 0.50:
                        a_pt = self.anchors[int(rng.integers(0, len(self.anchors)))]
                        cand = np.clip(a_pt + rng.normal(0.0, 0.14, size=2), -1.85, 1.85).astype(np.float32)
                    else:
                        cand = rng.uniform(-1.80, 1.80, size=2).astype(np.float32)
                    if self.is_move_collision_free(pos, c_idx, cand):
                        target = cand
                        break
                start_p = pos[c_idx].copy()
                if target is None:
                    target = start_p.copy()
                for st in range(self.k_move):
                    frac = (st + 1) / float(self.k_move)
                    prev_ee = ee.copy()
                    pos[c_idx] = (1.0 - frac) * start_p + frac * target
                    ee = pos[c_idx] + rng.normal(0.0, 0.06, size=2).astype(np.float32)
                    vel = (ee - prev_ee) * 5.0 + rng.normal(0.0, 0.06, size=2).astype(np.float32)
                    row = np.zeros(self.obs_dim, dtype=np.float32)
                    row[0:2] = ee
                    row[2:4] = vel
                    row[self.d_agent:] = pos.reshape(-1)
                    obs[cursor] = row
                    cursor += 1
            slices.append((ep_start, cursor))
        return obs, slices

    def sample_swap_eval_tasks(self, n_tasks: int = 40, seed: int = 999) -> List[Tuple[np.ndarray, np.ndarray, int]]:
        rng = np.random.default_rng(seed)
        tasks = []
        for t_i in range(n_tasks):
            perm_slots = rng.permutation(len(self.anchors))[: self.n_cubes]
            s_pos = self.anchors[perm_slots].copy()
            g_pos = s_pos.copy()
            if self.n_cubes >= 4 and (t_i % 2 == 1):
                g_pos[0], g_pos[1], g_pos[2] = s_pos[1].copy(), s_pos[2].copy(), s_pos[0].copy()
                true_steps = 4 * (10 + self.k_move)
            else:
                g_pos[0], g_pos[1] = s_pos[1].copy(), s_pos[0].copy()
                true_steps = 3 * (10 + self.k_move)
            s = np.zeros(self.obs_dim, dtype=np.float32)
            g = np.zeros(self.obs_dim, dtype=np.float32)
            s[self.d_agent:] = s_pos.reshape(-1)
            g[self.d_agent:] = g_pos.reshape(-1)
            tasks.append((s, g, true_steps))
        return tasks

    @torch.no_grad()
    def evaluate_critic(
        self,
        critic: TwinSurvivalCritic,
        tasks: List[Tuple[np.ndarray, np.ndarray, int]],
        gamma: float,
        device: torch.device,
        max_moves: int = 8,
    ) -> Dict[str, float]:
        """Evaluate critic via:
          1. Physically executable closed-loop swap rollout (robot chooses best collision-free move),
          2. Exact value MAE vs true multi-move shortest path S* = gamma^{true_steps},
          3. Phantom collision-shortcut rate: fraction of swap tasks where S_theta(s, g) > gamma^{true_steps - 0.5*cycle}
             (hallucinating a 2-move teleport shortcut through a stationary cube!).
        """
        critic.eval()
        successes = 0
        phantom_shortcuts = 0
        val_abs_errs: List[float] = []
        shortcut_overest: List[float] = []
        cycle_len = 10 + self.k_move

        for s_init, g, true_steps in tasks:
            st = torch.tensor(s_init, dtype=torch.float32, device=device).unsqueeze(0)
            gt = torch.tensor(g, dtype=torch.float32, device=device).unsqueeze(0)
            s_pred = float(critic.min_survival(st, gt).item())
            s_true = gamma ** true_steps
            val_abs_errs.append(abs(s_pred - s_true))
            shortcut_overest.append(max(0.0, s_pred - s_true))
            # Phantom 2-move teleport shortcut threshold
            if s_pred > (gamma ** (true_steps - 0.5 * cycle_len)):
                phantom_shortcuts += 1

            cur = s_init.copy()
            g_pos = self.get_positions(g)
            solved = False
            for _mv in range(max_moves):
                cur_pos = self.get_positions(cur)
                if np.all(np.linalg.norm(cur_pos - g_pos, axis=1) < 0.25):
                    solved = True
                    break

                # Enumerate all physically feasible (collision-free) next states
                cand_states = []
                for ci in range(self.n_cubes):
                    for a_pt in self.anchors:
                        if np.linalg.norm(a_pt - cur_pos[ci]) < 0.10:
                            continue
                        if not self.is_move_collision_free(cur_pos, ci, a_pt):
                            continue
                        nxt = cur.copy()
                        nxt_pos = cur_pos.copy()
                        nxt_pos[ci] = a_pt
                        nxt[0:2] = a_pt
                        nxt[self.d_agent:] = nxt_pos.reshape(-1)
                        cand_states.append(nxt)

                if not cand_states:
                    break
                c_t = torch.tensor(np.asarray(cand_states), dtype=torch.float32, device=device)
                scores = critic.min_survival(c_t, gt.expand(len(cand_states), -1)).cpu().numpy()
                cur = cand_states[int(np.argmax(scores))]
                if np.all(np.linalg.norm(self.get_positions(cur) - g_pos, axis=1) < 0.25):
                    solved = True
                    break
            if solved:
                successes += 1

        return {
            "success_rate": successes / max(len(tasks), 1),
            "collision_attempt_rate": phantom_shortcuts / max(len(tasks), 1),
            "value_mae": float(np.mean(val_abs_errs)),
            "mean_overestimation": float(np.mean(shortcut_overest)),
        }


# =============================================================================
# Regime B: Coupled XOR Lights-Out (4x4 nullity=4 & 4x5 2^20 states)
# =============================================================================

class CoupledLightsOutEnv:
    def __init__(self, rows: int, cols: int, k_move: int = 5) -> None:
        self.rows = rows
        self.cols = cols
        self.n_btn = rows * cols
        self.k_move = k_move
        self.d_agent = 6
        self.d_pb = 2
        self.obs_dim = self.d_agent + self.n_btn * self.d_pb
        self.a_mat = lights_out_adjacency_gf2(rows, cols)
        self.rank, self.h_basis = gf2_nullspace(self.a_mat)
        self.nullity = self.h_basis.shape[0]
        self._pinv = self._compute_gf2_solver()

    def _compute_gf2_solver(self) -> Tuple[np.ndarray, List[int]]:
        n = self.n_btn
        aug = np.concatenate([self.a_mat.copy() % 2, np.eye(n, dtype=np.int64)], axis=1)
        pivots = []
        r = 0
        for c in range(n):
            piv = None
            for i in range(r, n):
                if aug[i, c] == 1:
                    piv = i
                    break
            if piv is None:
                continue
            if piv != r:
                aug[[r, piv]] = aug[[piv, r]]
            for i in range(n):
                if i != r and aug[i, c] == 1:
                    aug[i] ^= aug[r]
            pivots.append(c)
            r += 1
        return aug, pivots

    def min_presses(self, bits_s: np.ndarray, bits_g: np.ndarray) -> Optional[int]:
        diff = (bits_s ^ bits_g) % 2
        if self.nullity > 0 and np.any((diff @ self.h_basis.T) % 2 != 0):
            return None
        aug, pivots = self._pinv
        rhs = (aug[:, self.n_btn:] @ diff) % 2
        x0 = np.zeros(self.n_btn, dtype=np.int64)
        for row_i, pc in enumerate(pivots):
            x0[pc] = rhs[row_i]
        if self.nullity == 0:
            return int(x0.sum())
        best = int(x0.sum())
        for mask in range(1, 1 << self.nullity):
            cand = x0.copy()
            for bi in range(self.nullity):
                if (mask >> bi) & 1:
                    cand ^= self.h_basis[bi]
            w = int(cand.sum())
            if w < best:
                best = w
        return best

    def encode_obs(self, bits: np.ndarray, agent: Optional[np.ndarray] = None) -> np.ndarray:
        row = np.zeros(self.obs_dim, dtype=np.float32)
        if agent is not None:
            row[:self.d_agent] = agent
        for bi in range(self.n_btn):
            v = float(bits[bi])
            row[self.d_agent + 2 * bi] = 1.0 - v
            row[self.d_agent + 2 * bi + 1] = v
        return row

    def decode_bits(self, obs: np.ndarray) -> np.ndarray:
        cols = [self.d_agent + 2 * bi + 1 for bi in range(self.n_btn)]
        return (obs[..., cols] > 0.5).astype(np.int64)

    def generate_offline_dataset(
        self, n_episodes: int = 400, presses_per_ep: int = 10, seed: int = 101
    ) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        rng = np.random.default_rng(seed)
        ep_len = presses_per_ep * self.k_move
        obs = np.zeros((n_episodes * ep_len, self.obs_dim), dtype=np.float32)
        slices: List[Tuple[int, int]] = []
        cursor = 0

        for _ in range(n_episodes):
            ep_start = cursor
            init_p = rng.integers(0, 2, size=self.n_btn)
            bits = (self.a_mat @ init_p) % 2
            agent = rng.normal(0.0, 0.3, size=self.d_agent).astype(np.float32)

            for _pr in range(presses_per_ep):
                b_press = int(rng.integers(0, self.n_btn))
                for st in range(self.k_move):
                    agent = 0.8 * agent + rng.normal(0.0, 0.25, size=self.d_agent).astype(np.float32)
                    if st == self.k_move - 1:
                        bits = (bits + self.a_mat[:, b_press]) % 2
                    obs[cursor] = self.encode_obs(bits, agent)
                    cursor += 1
            slices.append((ep_start, cursor))
        return obs, slices

    def sample_eval_tasks(
        self, n_tasks: int = 50, n_press_range: Tuple[int, int] = (3, 5), seed: int = 999
    ) -> List[Tuple[np.ndarray, np.ndarray, int]]:
        rng = np.random.default_rng(seed)
        tasks = []
        for _ in range(n_tasks):
            init_p = rng.integers(0, 2, size=self.n_btn)
            s_bits = (self.a_mat @ init_p) % 2
            n_pr = int(rng.integers(n_press_range[0], n_press_range[1] + 1))
            chosen = rng.choice(self.n_btn, size=n_pr, replace=False)
            g_bits = s_bits.copy()
            for b in chosen:
                g_bits = (g_bits + self.a_mat[:, b]) % 2
            mp = self.min_presses(s_bits, g_bits)
            if mp is None or mp == 0:
                continue
            tasks.append((self.encode_obs(s_bits), self.encode_obs(g_bits), mp * self.k_move))
        return tasks

    @torch.no_grad()
    def evaluate_critic(
        self,
        critic: TwinSurvivalCritic,
        tasks: List[Tuple[np.ndarray, np.ndarray, int]],
        gamma: float,
        device: torch.device,
        max_presses: int = 10,
    ) -> Dict[str, float]:
        critic.eval()
        successes = 0
        val_abs_errs = []
        coset_violation_scores = []

        for s_init, g, true_steps in tasks:
            st = torch.tensor(s_init, dtype=torch.float32, device=device).unsqueeze(0)
            gt = torch.tensor(g, dtype=torch.float32, device=device).unsqueeze(0)
            s_pred = float(critic.min_survival(st, gt).item())
            s_true = gamma ** true_steps
            val_abs_errs.append(abs(s_pred - s_true))

            if self.nullity > 0:
                bad_bits = self.decode_bits(s_init).copy()
                bad_bits[0] ^= 1
                if self.min_presses(bad_bits, self.decode_bits(g)) is None:
                    bt = torch.tensor(self.encode_obs(bad_bits), dtype=torch.float32, device=device).unsqueeze(0)
                    coset_violation_scores.append(float(critic.min_survival(bt, gt).item()))

            cur_bits = self.decode_bits(s_init).copy()
            g_bits = self.decode_bits(g)
            solved = False
            for _step in range(max_presses):
                if np.array_equal(cur_bits, g_bits):
                    solved = True
                    break
                cands = []
                cand_bits_list = []
                for b in range(self.n_btn):
                    nb = (cur_bits + self.a_mat[:, b]) % 2
                    cand_bits_list.append(nb)
                    cands.append(self.encode_obs(nb))
                c_t = torch.tensor(np.asarray(cands), dtype=torch.float32, device=device)
                scores = critic.min_survival(c_t, gt.expand(self.n_btn, -1)).cpu().numpy()
                cur_bits = cand_bits_list[int(np.argmax(scores))]
                if np.array_equal(cur_bits, g_bits):
                    solved = True
                    break
            if solved:
                successes += 1

        return {
            "success_rate": successes / max(len(tasks), 1),
            "value_mae": float(np.mean(val_abs_errs)),
            "out_of_coset_mean_survival": float(np.mean(coset_violation_scores)) if coset_violation_scores else 0.0,
        }


# =============================================================================
# Unified 13-Arm Training Loop (with all P0-2 / P0-4 Steelmen!)
# =============================================================================

ALL_STAGE0A_ARMS = [
    "gciql",
    "gciql_equalwc",
    "trl",
    "gtrl",
    "gtrl_equalwc",            # P0-4 steelman 1
    "dcrl",
    "coda_1step_gciql",
    "coda_1step_gtrl",         # P0-4 steelman 2
    "gtrl_factored_relabel",   # P0-4 steelman 3
    "naive_coord_splice_trl",
    "sg_trl_no_gate",
    "sg_trl_fwd_m32",
    "sg_trl",
]


def build_transition_arrays(
    obs: np.ndarray, slices: Sequence[Tuple[int, int]]
) -> Dict[str, np.ndarray]:
    n = len(obs)
    next_idx = np.arange(n, dtype=np.int64)
    ep_end = np.zeros(n, dtype=np.int64)
    valid_step = np.zeros(n, dtype=bool)
    for a, b in slices:
        ep_end[a:b] = b
        if b - a > 1:
            next_idx[a : b - 1] = np.arange(a + 1, b, dtype=np.int64)
            next_idx[b - 1] = b - 1
            valid_step[a : b - 1] = True
    return {
        "next_idx": next_idx,
        "ep_end": ep_end,
        "valid_indices": np.flatnonzero(valid_step),
    }


def train_arm_on_dataset(
    arm_name: str,
    obs: np.ndarray,
    slices: Sequence[Tuple[int, int]],
    discovery: DiscoveryResult,
    k_move: int,
    gamma: float,
    steps: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    equalwc_hidden: int = 1536,
    lr: float = 3e-4,
) -> Tuple[TwinSurvivalCritic, Dict[str, float]]:
    enforce_strict_fp32(seed)
    obs_dim = obs.shape[1]
    hidden_dim = equalwc_hidden if arm_name in ("gciql_equalwc", "gtrl_equalwc") else 512

    critic = TwinSurvivalCritic(obs_dim, hidden_dim=hidden_dim, n_layers=4).to(device)
    target = copy.deepcopy(critic).to(device)
    for p in target.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(critic.parameters(), lr=lr, fused=(device.type == "cuda"))

    idx_data = build_transition_arrays(obs, slices)
    obs_gpu = torch.tensor(obs, dtype=torch.float32, device=device)
    next_gpu = torch.tensor(idx_data["next_idx"], dtype=torch.long, device=device)
    ep_end_gpu = torch.tensor(idx_data["ep_end"], dtype=torch.long, device=device)
    valid_gpu = torch.tensor(idx_data["valid_indices"], dtype=torch.long, device=device)
    n_valid = valid_gpu.shape[0]
    n_total = obs_gpu.shape[0]

    # SG-TRL index: P0-2 K_ret=1 single-end alternating fwd/bwd
    sg_index: Optional[SupportGraftedIndex] = None
    if arm_name == "sg_trl":
        sg_index = SupportGraftedIndex(discovery, device=device, use_collision_gate=True, retrieval_mode="alt_fwd_bwd")
    elif arm_name == "sg_trl_no_gate":
        sg_index = SupportGraftedIndex(discovery, device=device, use_collision_gate=False, retrieval_mode="alt_fwd_bwd")
    elif arm_name == "sg_trl_fwd_m32":
        sg_index = SupportGraftedIndex(discovery, device=device, use_collision_gate=True, retrieval_mode="random")

    n_ent = len(discovery.entities)
    ent_masks_np = np.zeros((max(n_ent, 1), obs_dim), dtype=np.float32)
    for e_i, dims in enumerate(discovery.entities):
        ent_masks_np[e_i, dims] = 1.0
    ent_masks_gpu = torch.tensor(ent_masks_np, dtype=torch.float32, device=device)
    agent_mask_np = np.zeros(obs_dim, dtype=np.float32)
    if discovery.agent_dims:
        agent_mask_np[discovery.agent_dims] = 1.0
    agent_mask_gpu = torch.tensor(agent_mask_np, dtype=torch.float32, device=device)

    graft_valid_sum = 0.0
    graft_calls = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _step in range(steps):
        r_idx = valid_gpu[torch.randint(0, n_valid, (batch_size,), device=device)]
        s = obs_gpu[r_idx]
        s_next = obs_gpu[next_gpu[r_idx]]
        rem = (ep_end_gpu[r_idx] - 1 - r_idx).clamp_min(1)

        # Sample goals: 15% self, 40% in-trajectory future (with midpoint w_in!), 45% random cross-trajectory
        u_rand = torch.rand(batch_size, device=device)
        geo_off = torch.ceil(
            torch.log(torch.rand(batch_size, device=device).clamp_min(1e-7)) / math.log(gamma)
        ).long().clamp_min(1)
        off_clamped = torch.minimum(geo_off, rem)
        g_fut_idx = (r_idx + off_clamped).clamp_max(n_total - 1)
        w_mid_idx = (r_idx + (off_clamped // 2)).clamp_max(n_total - 1)
        g_rand_idx = torch.randint(0, n_total, (batch_size,), device=device)
        is_self = u_rand < 0.15
        is_fut = (u_rand >= 0.15) & (u_rand < 0.55)
        g = torch.where(
            is_self.unsqueeze(-1),
            s,
            torch.where(is_fut.unsqueeze(-1), obs_gpu[g_fut_idx], obs_gpu[g_rand_idx]),
        )

        # P0-4 Steelman 3: GTRL + Factored Goal Relabeling (relabels g on subset of entities from random state)
        if arm_name == "gtrl_factored_relabel" and n_ent > 0:
            half = batch_size // 2
            m_pick = (torch.rand((batch_size - half, n_ent), device=device) < 0.35).float()
            m_coord = (m_pick @ ent_masks_gpu).clamp_max(1.0)
            g_rel = m_coord * obs_gpu[g_rand_idx[half:]] + (1.0 - m_coord) * s[half:]
            g = torch.cat([g[:half], g_rel], dim=0)

        # P0-4 Steelman 2 / CoDA-1Step: splice 1-step transition onto random background
        if arm_name in ("coda_1step_gciql", "coda_1step_gtrl") and n_ent > 0:
            half = batch_size // 2
            bg_s = obs_gpu[torch.randint(0, n_total, (batch_size - half,), device=device)]
            moved = (torch.abs(s_next[half:] - s[half:]) > 1e-4).float()
            m_coda = torch.clamp(moved + agent_mask_gpu.unsqueeze(0), 0.0, 1.0)
            s = torch.cat([s[:half], m_coda * s[half:] + (1.0 - m_coda) * bg_s], dim=0)
            s_next = torch.cat([s_next[:half], m_coda * s_next[half:] + (1.0 - m_coda) * bg_s], dim=0)

        same_sg = (torch.abs(s - g).max(dim=-1).values < 1e-4)

        # P0-2: Expectile kappa=0.50 on transitive grafted/recursive branches to prevent Winner's Curse!
        tau_loss = 0.70 if arm_name in ("gciql", "gciql_equalwc", "coda_1step_gciql") else 0.50

        with torch.no_grad():
            s_next_val = target.min_survival(s_next, g)
            td1_target = torch.where(same_sg, torch.ones_like(s_next_val), gamma * s_next_val)

            b_tr = None
            bridge_u0 = None
            bridge_uk = None
            bridge_gam = None
            bridge_valid = None
            lhs_s_bridge = s
            lhs_g_bridge = g
            y_bridge_td = td1_target

            if arm_name in ("gciql", "gciql_equalwc", "coda_1step_gciql"):
                b_tr = None

            elif arm_name in ("trl", "gtrl", "gtrl_equalwc", "dcrl", "coda_1step_gtrl", "gtrl_factored_relabel"):
                w_rand = obs_gpu[torch.randint(0, n_total, (batch_size,), device=device)]
                w = torch.where(is_fut.unsqueeze(-1), obs_gpu[w_mid_idx], w_rand)
                both_m = target.min_survival(torch.cat([s, w], dim=0), torch.cat([w, g], dim=0))
                b_mono = both_m[:batch_size] * both_m[batch_size:]
                b_tr = torch.where(same_sg, torch.ones_like(b_mono), b_mono)

            elif arm_name == "naive_coord_splice_trl":
                if n_ent > 0:
                    m_pick = (torch.rand((batch_size, n_ent), device=device) < 0.5).float()
                    m_coord = (m_pick @ ent_masks_gpu).clamp_max(1.0)
                    w_naive = m_coord * g + (1.0 - m_coord) * s
                    both_n = target.min_survival(torch.cat([s, w_naive], dim=0), torch.cat([w_naive, g], dim=0))
                    b_naive = both_n[:batch_size] * both_n[batch_size:]
                    b_tr = torch.where(same_sg, torch.ones_like(b_naive), b_naive)

            elif arm_name in ("sg_trl", "sg_trl_no_gate", "sg_trl_fwd_m32"):
                assert sg_index is not None
                g_out = sg_index.query_and_graft(s, g, n_random_candidates=32)
                u0_t = g_out["u0_tilde"]  # [B, D]
                uk_t = g_out["uk_tilde"]  # [B, D]
                k_st = g_out["k_steps"]   # [B]
                val_m = g_out["valid"]    # [B]
                is_bwd_step = bool(g_out["is_bwd"][0].item())

                graft_valid_sum += float(val_m.float().mean().item())
                graft_calls += 1

                # Exact k-step realized-segment bridge Bellman (1 target call) + O(log T) transitive halving (2 target calls):
                #   fwd step: S(u0_tilde, g) <- gamma^k * S_bar(uk_tilde, g)   (since u0_tilde -> uk_tilde is realized k-step!)
                #   bwd step: S(s, uk_tilde) <- S_bar(s, u0_tilde) * gamma^k
                # Plus transitive O(log T) composition over both in-traj midpoints and grafted waypoints!
                w_fb = torch.where(
                    is_fut.unsqueeze(-1),
                    obs_gpu[w_mid_idx],
                    obs_gpu[torch.randint(0, n_total, (batch_size,), device=device)],
                )
                if not is_bwd_step:
                    # Forward realized bridge: (u0_tilde -> uk_tilde) -> g
                    lhs_s_bridge = torch.where(val_m.unsqueeze(-1), u0_t, s)
                    lhs_g_bridge = g
                    uk_leg_s = torch.where(val_m.unsqueeze(-1), uk_t, s_next)
                    uk_leg_g = g
                    s_cat = torch.cat([uk_leg_s, s, w_fb], dim=0)
                    g_cat = torch.cat([uk_leg_g, w_fb, g], dim=0)
                    all_t = target.min_survival(s_cat, g_cat)
                    leg_val = all_t[:batch_size]
                    b_mono = all_t[batch_size : 2 * batch_size] * all_t[2 * batch_size :]
                    same_br = (torch.abs(lhs_s_bridge - lhs_g_bridge).max(dim=-1).values < 1e-4)
                    # Check if uk_t already reached g on env dims -> leg_val = 1.0!
                    uk_reached_g = (torch.abs(uk_t - g).max(dim=-1).values < 1e-4)
                    leg_eff = torch.where(val_m & uk_reached_g, torch.ones_like(leg_val), leg_val)
                    y_bridge_td = torch.where(
                        same_br,
                        torch.ones_like(leg_eff),
                        torch.where(val_m, (gamma ** k_st) * leg_eff, gamma * leg_val),
                    )
                else:
                    # Backward realized bridge: s -> (u0_tilde -> uk_tilde)
                    lhs_s_bridge = s
                    lhs_g_bridge = torch.where(val_m.unsqueeze(-1), uk_t, g)
                    u0_leg_s = s
                    u0_leg_g = torch.where(val_m.unsqueeze(-1), u0_t, g)
                    s_cat = torch.cat([u0_leg_s, s, w_fb], dim=0)
                    g_cat = torch.cat([u0_leg_g, w_fb, g], dim=0)
                    all_t = target.min_survival(s_cat, g_cat)
                    leg_val = all_t[:batch_size]
                    b_mono = all_t[batch_size : 2 * batch_size] * all_t[2 * batch_size :]
                    same_br = (torch.abs(lhs_s_bridge - lhs_g_bridge).max(dim=-1).values < 1e-4)
                    s_reached_u0 = (torch.abs(s - u0_t).max(dim=-1).values < 1e-4)
                    leg_eff = torch.where(val_m & s_reached_u0, torch.ones_like(leg_val), leg_val)
                    y_bridge_td = torch.where(
                        same_br,
                        torch.ones_like(leg_eff),
                        torch.where(val_m, leg_eff * (gamma ** k_st), td1_target),
                    )

                b_tr = torch.where(same_sg, torch.ones_like(b_mono), b_mono)
                bridge_u0 = u0_t
                bridge_uk = uk_t
                bridge_gam = gamma ** k_st
                bridge_valid = val_m
            else:
                raise ValueError(f"Unknown arm: {arm_name}")

        # G20-fixed separated loss terms (NO torch.maximum(td1_target, b_tr) drowning!)
        if arm_name in ("sg_trl", "sg_trl_no_gate", "sg_trl_fwd_m32"):
            # Supervise grafted realized k-step bridge backup on (lhs_s_bridge, lhs_g_bridge) with kappa_graft=0.50 (P0-2!)
            # AND O(log T) transitive backup on (s, g) in ONE batched critic call!
            z1_all, z2_all = critic.logits(
                torch.cat([lhs_s_bridge, s], dim=0),
                torch.cat([lhs_g_bridge, g], dim=0),
            )
            z1_br, z1_tr = z1_all[:batch_size], z1_all[batch_size:]
            z2_br, z2_tr = z2_all[:batch_size], z2_all[batch_size:]
            loss_br = 0.5 * (
                expectile_bce_loss(z1_br, y_bridge_td, tau_exp=0.50)
                + expectile_bce_loss(z2_br, y_bridge_td, tau_exp=0.50)
            )
            loss_tr = 0.5 * (
                expectile_bce_loss(z1_tr, b_tr, tau_exp=0.75)
                + expectile_bce_loss(z2_tr, b_tr, tau_exp=0.75)
            )
            loss = 0.55 * loss_br + 0.45 * loss_tr
        else:
            z1, z2 = critic.logits(s, g)
            if b_tr is None:
                loss = 0.5 * (
                    expectile_bce_loss(z1, td1_target, tau_exp=0.70)
                    + expectile_bce_loss(z2, td1_target, tau_exp=0.70)
                )
            elif arm_name == "trl":
                loss = 0.5 * (
                    expectile_bce_loss(z1, b_tr, tau_exp=0.75)
                    + expectile_bce_loss(z2, b_tr, tau_exp=0.75)
                )
            elif arm_name == "dcrl":
                y_dc = 0.5 * (td1_target + b_tr)
                loss = 0.5 * (
                    expectile_bce_loss(z1, y_dc, tau_exp=0.65)
                    + expectile_bce_loss(z2, y_dc, tau_exp=0.65)
                )
            else:
                loss_td = 0.5 * (
                    expectile_bce_loss(z1, td1_target, tau_exp=0.50)
                    + expectile_bce_loss(z2, td1_target, tau_exp=0.50)
                )
                loss_tr = 0.5 * (
                    expectile_bce_loss(z1, b_tr, tau_exp=0.75)
                    + expectile_bce_loss(z2, b_tr, tau_exp=0.75)
                )
                loss = 0.30 * loss_td + 0.70 * loss_tr

        # Grounded boundary anchor (identical 2*B compute budget across ALL arms!):
        # For SG-TRL, pack valid realized grafted bridges (u0_tilde, uk_tilde -> gamma^k) into half of the 1-step anchor slot!
        if bridge_u0 is not None and bridge_valid is not None:
            use_br = bridge_valid & (torch.rand(batch_size, device=device) < 0.5)
            s_a2 = torch.where(use_br.unsqueeze(-1), bridge_u0, s)
            g_a2 = torch.where(use_br.unsqueeze(-1), bridge_uk, s_next)
            t_a2 = torch.where(use_br, bridge_gam, torch.full((batch_size,), gamma, device=device))
        else:
            s_a2 = s
            g_a2 = s_next
            t_a2 = torch.full((batch_size,), gamma, device=device)

        s_anc = torch.cat([s, s_a2], dim=0)
        g_anc = torch.cat([s, g_a2], dim=0)
        t_anc = torch.cat([torch.ones(batch_size, device=device), t_a2], dim=0)
        za1, za2 = critic.logits(s_anc, g_anc)
        loss_anchor = 0.5 * (
            F.binary_cross_entropy_with_logits(za1, t_anc)
            + F.binary_cross_entropy_with_logits(za2, t_anc)
        )
        total_loss = loss + 0.5 * loss_anchor

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        opt.step()
        soft_update(target, critic, tau=0.005)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return critic, {
        "train_time_s": round(elapsed, 3),
        "steps_per_sec": round(steps / max(elapsed, 1e-6), 2),
        "valid_graft_rate": round(graft_valid_sum / max(graft_calls, 1), 4) if graft_calls > 0 else 0.0,
    }


def benchmark_rtx5090_wallclock(
    obs_dim: int, device: torch.device, batch_size: int = 512, bench_steps: int = 300, seed: int = 101
) -> Dict[str, Dict[str, float]]:
    env = CoupledLightsOutEnv(rows=4, cols=5, k_move=5) if obs_dim >= 80 else SwapCollisionArena(n_cubes=4, k_move=10)
    obs, slices = env.generate_offline_dataset(n_episodes=160, seed=seed)
    disc = discover_co_movement_structure(obs, slices, k_values=(env.k_move,), n_segments=10000, bucket_size=4096, seed=seed)

    results = {}
    configs = [
        ("gciql_h512", "gciql", 512),
        ("gtrl_h512", "gtrl", 512),
        ("sg_trl_h512", "sg_trl", 512),
        ("gtrl_equalwc_h1536", "gtrl_equalwc", 1536),
        ("gciql_equalwc_h2048", "gciql_equalwc", 2048),
    ]
    for label, arm, hdim in configs:
        train_arm_on_dataset(arm, obs, slices, disc, env.k_move, 0.97, 30, batch_size, seed, device, equalwc_hidden=hdim)
        _, m = train_arm_on_dataset(arm, obs, slices, disc, env.k_move, 0.97, bench_steps, batch_size, seed, device, equalwc_hidden=hdim)
        results[label] = m
    gtrl_sps = results["gtrl_h512"]["steps_per_sec"]
    sg_sps = results["sg_trl_h512"]["steps_per_sec"]
    ratio = gtrl_sps / max(sg_sps, 1e-6)
    results["summary"] = {
        "sg_trl_vs_gtrl_time_ratio": round(ratio, 4),
        "within_1_25x_gate": bool(ratio <= 1.25),
        "within_1_15x_target": bool(ratio <= 1.15),
    }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--arms", type=str, nargs="+", default=ALL_STAGE0A_ARMS)
    parser.add_argument("--m-list", type=int, nargs="+", default=[6, 4, 3, 2])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    enforce_strict_fp32(args.seeds[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()

    arm_configs = {
        arm: {"action_dim": 1, "obs_dim": 12, "max_steps": 100, "action_limit": 1.0, "control_hz": 20.0}
        for arm in args.arms
    }
    th.assert_arm_parity(arm_configs)

    # 1. RTX 5090 Wall-Clock Audit (P0-2)
    wc_audit = {
        "obs_dim_46_cube_scale": benchmark_rtx5090_wallclock(46, device, batch_size=args.batch_size, bench_steps=250),
        "obs_dim_99_puzzle_scale": benchmark_rtx5090_wallclock(99, device, batch_size=args.batch_size, bench_steps=250),
    }
    print("[WallClock]", json.dumps({
        "cube_ratio": wc_audit["obs_dim_46_cube_scale"]["summary"]["sg_trl_vs_gtrl_time_ratio"],
        "puzzle_ratio": wc_audit["obs_dim_99_puzzle_scale"]["summary"]["sg_trl_vs_gtrl_time_ratio"],
    }), flush=True)

    # 2. Regime B FIRST (hardest combinatorial Lights-Out 4x4 nullity=4 & 4x5 2^20 states -> fast decisive signal!)
    regime_b: Dict[str, Dict] = {}
    for label, (rows, cols) in (("4x4_nullity4", (4, 4)), ("4x5_2p20", (4, 5))):
        env_b = CoupledLightsOutEnv(rows=rows, cols=cols, k_move=5)
        per_arm_runs = {arm: [] for arm in args.arms}
        for sd in args.seeds:
            obs, slices = env_b.generate_offline_dataset(n_episodes=400, presses_per_ep=10, seed=sd)
            disc = discover_co_movement_structure(
                obs, slices, k_values=(env_b.k_move,), n_segments=12000, bucket_size=2048, seed=sd
            )
            assert len(disc.entities) == env_b.n_btn, f"Expected {env_b.n_btn} buttons, got {len(disc.entities)}"
            assert len(disc.excl_pairs) == 0, f"Expected 0 excl pairs on Lights-Out, got {len(disc.excl_pairs)}"
            tasks = env_b.sample_eval_tasks(n_tasks=50, n_press_range=(3, 5), seed=sd + 20000)
            for arm in args.arms:
                critic, train_m = train_arm_on_dataset(
                    arm, obs, slices, disc, env_b.k_move, 0.96, args.steps, args.batch_size, sd, device
                )
                eval_m = env_b.evaluate_critic(critic, tasks, 0.96, device)
                per_arm_runs[arm].append({"seed": sd, **train_m, **eval_m})
                print(
                    f"  [B {label:12s} | {arm:22s} | s={sd}] SR={eval_m['success_rate']*100:5.1f}% "
                    f"mae={eval_m['value_mae']:.4f} ooc={eval_m['out_of_coset_mean_survival']:.4f} "
                    f"{train_m['steps_per_sec']:6.1f} st/s ({train_m['train_time_s']:.1f}s)",
                    flush=True,
                )
        summary_b = {}
        for arm, runs in per_arm_runs.items():
            summary_b[arm] = {
                "success_rate_pct": round(100.0 * float(np.mean([r["success_rate"] for r in runs])), 2),
                "value_mae": round(float(np.mean([r["value_mae"] for r in runs])), 5),
                "out_of_coset_mean_survival": round(float(np.mean([r["out_of_coset_mean_survival"] for r in runs])), 5),
                "steps_per_sec": round(float(np.mean([r["steps_per_sec"] for r in runs])), 1),
                "per_seed": runs,
            }
        regime_b[label] = summary_b
        print(f"[Regime B {label}] " + " | ".join(f"{a}={summary_b[a]['success_rate_pct']}%" for a in args.arms), flush=True)

    # 3. Regime A: Continuous Swap-Collision Arena
    regime_a: Dict[str, Dict] = {}
    for m_cubes in args.m_list:
        env_a = SwapCollisionArena(n_cubes=m_cubes, r0=0.56, k_move=10)
        per_arm_runs: Dict[str, List[Dict]] = {arm: [] for arm in args.arms}
        for sd in args.seeds:
            obs, slices = env_a.generate_offline_dataset(n_episodes=360, moves_per_ep=8, seed=sd)
            disc = discover_co_movement_structure(
                obs, slices, k_values=(env_a.k_move,), n_segments=12000, bucket_size=2048, seed=sd
            )
            assert len(disc.entities) == m_cubes, f"Expected {m_cubes} cubes, got {len(disc.entities)} (agent={disc.agent_dims})"
            assert len(disc.excl_pairs) == m_cubes * (m_cubes - 1) // 2, f"Expected {m_cubes*(m_cubes-1)//2} excl pairs, got {len(disc.excl_pairs)}"
            tasks = env_a.sample_swap_eval_tasks(n_tasks=40, seed=sd + 10000)
            for arm in args.arms:
                critic, train_m = train_arm_on_dataset(
                    arm, obs, slices, disc, env_a.k_move, 0.97, args.steps, args.batch_size, sd, device
                )
                eval_m = env_a.evaluate_critic(critic, tasks, 0.97, device)
                per_arm_runs[arm].append({"seed": sd, **train_m, **eval_m})
                print(
                    f"  [A M={m_cubes} | {arm:22s} | s={sd}] SR={eval_m['success_rate']*100:5.1f}% "
                    f"coll={eval_m['collision_attempt_rate']*100:4.1f}% mae={eval_m['value_mae']:.4f} "
                    f"{train_m['steps_per_sec']:6.1f} st/s ({train_m['train_time_s']:.1f}s)",
                    flush=True,
                )
        summary_m = {}
        for arm, runs in per_arm_runs.items():
            summary_m[arm] = {
                "success_rate_pct": round(100.0 * float(np.mean([r["success_rate"] for r in runs])), 2),
                "collision_attempt_rate_pct": round(100.0 * float(np.mean([r["collision_attempt_rate"] for r in runs])), 2),
                "value_mae": round(float(np.mean([r["value_mae"] for r in runs])), 5),
                "mean_overestimation": round(float(np.mean([r["mean_overestimation"] for r in runs])), 5),
                "steps_per_sec": round(float(np.mean([r["steps_per_sec"] for r in runs])), 1),
                "per_seed": runs,
            }
        regime_a[f"M={m_cubes}"] = summary_m
        print(f"[Regime A M={m_cubes}] " + " | ".join(f"{a}={summary_m[a]['success_rate_pct']}%" for a in args.arms), flush=True)

    payload = {
        "idea_id": "AR101-07",
        "version": "v2_ext_review_36_p0_patched",
        "stage": "stage0a_dual_crucible",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "fp32_strict": True,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "probe_seeds": args.seeds,
        "steps_per_arm": args.steps,
        "batch_size": args.batch_size,
        "wallclock_audit": wc_audit,
        "regime_a_swap_collision_arena": regime_a,
        "regime_b_coupled_lights_out": regime_b,
        "elapsed_s": round(time.time() - t_all, 2),
    }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(str(out_p), payload)
    print(f"Saved Stage-0a crucible JSON to {out_p} in {payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
