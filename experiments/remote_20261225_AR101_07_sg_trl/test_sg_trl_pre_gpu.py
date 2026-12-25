"""AR101-07 Pre-GPU Hard Unit Assertions (4/4) & Real OGBench 3M/5M Offline Physical Audit.

Strictly FP32 (allow_tf32=False). Incorporates External Review #36 P0-1/P0-3 fixes:
  1. assert_unsupervised_jaccard_entity_and_cross_discovery (4-cube d_s=46 & 4x5 Lights-Out d_s=99)
  2. assert_coset_parity_preservation_and_naive_violation (4x4 nullity=4 & 4x5, 10k queries, K_ret=1 single-end)
  3. assert_pairwise_collision_gate_precision_recall (4-cube Swap-Collision: endpoints + mid-segment + gravity)
  4. assert_exact_triangle_validity_and_zero_overestimation (strongly connected 6-ring swap graph, exact BFS)
  + Real OGBench 3M/5M .npz physical health audit (cube-triple, puzzle-4x5, puzzle-4x6):
      I_agent accuracy, entity ARI, real cm single-end vs joint error, E_excl, gravity axis, valid bridge rate.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from sg_trl import (
    SupportGraftedIndex,
    discover_co_movement_structure,
    enforce_strict_fp32,
    extract_episode_slices,
)


def adjusted_rand_index(labels_true: Sequence[int], labels_pred: Sequence[int]) -> float:
    t = np.asarray(labels_true, dtype=np.int64)
    p = np.asarray(labels_pred, dtype=np.int64)
    n = len(t)
    if n <= 1:
        return 1.0
    _, t_inv = np.unique(t, return_inverse=True)
    _, p_inv = np.unique(p, return_inverse=True)
    n_t = int(t_inv.max()) + 1
    n_p = int(p_inv.max()) + 1
    cont = np.zeros((n_t, n_p), dtype=np.int64)
    np.add.at(cont, (t_inv, p_inv), 1)

    def comb2(x: np.ndarray) -> np.ndarray:
        return x * (x - 1) // 2

    sum_comb_c = int(comb2(cont).sum())
    sum_comb_t = int(comb2(cont.sum(axis=1)).sum())
    sum_comb_p = int(comb2(cont.sum(axis=0)).sum())
    total_comb = n * (n - 1) // 2
    expected = (sum_comb_t * sum_comb_p) / max(total_comb, 1)
    max_idx = 0.5 * (sum_comb_t + sum_comb_p)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if sum_comb_c == expected else 0.0
    return float((sum_comb_c - expected) / denom)


def lights_out_adjacency_gf2(rows: int, cols: int) -> np.ndarray:
    k = rows * cols
    a = np.zeros((k, k), dtype=np.int64)
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    a[nr * cols + nc, idx] = 1
    return a


def gf2_nullspace(mat: np.ndarray) -> Tuple[int, np.ndarray]:
    m = (mat.copy() % 2).astype(np.int64)
    nrows, ncols = m.shape
    pivots: List[int] = []
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, nrows):
            if m[i, c] == 1:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            m[[r, piv]] = m[[piv, r]]
        for i in range(nrows):
            if i != r and m[i, c] == 1:
                m[i] ^= m[r]
        pivots.append(c)
        r += 1
    rank = len(pivots)
    free_cols = [c for c in range(ncols) if c not in pivots]
    basis = np.zeros((len(free_cols), ncols), dtype=np.int64)
    for bi, fc in enumerate(free_cols):
        basis[bi, fc] = 1
        for row_i, pc in enumerate(pivots):
            if m[row_i, fc] == 1:
                basis[bi, pc] = 1
    return rank, basis


def generate_synthetic_4cube_arena(
    n_episodes: int = 240,
    ep_len: int = 120,
    n_cubes: int = 4,
    r0: float = 0.56,
    seed: int = 101,
) -> Tuple[np.ndarray, List[Tuple[int, int]], Dict]:
    """4-cube Swap-Collision Arena (d_s = 10 + 4*9 = 46, OGBench-scale workspace [-2, 2])."""
    rng = np.random.default_rng(seed)
    d_agent = 10
    d_cube = 9
    d_obs = d_agent + n_cubes * d_cube
    assert d_obs == 46

    obs = np.zeros((n_episodes * ep_len, d_obs), dtype=np.float32)
    slices: List[Tuple[int, int]] = []
    lo, hi = -2.0, 2.0  # span = 4.0 > 2.05 (like OGBench xyz_scaler=10.0!)

    def sample_non_overlapping_pos() -> np.ndarray:
        pos = np.zeros((n_cubes, 3), dtype=np.float32)
        for i in range(n_cubes):
            for _ in range(500):
                p = np.array([rng.uniform(lo, hi), rng.uniform(lo, hi), 0.2], dtype=np.float32)
                if all(np.linalg.norm(p[:2] - pos[j, :2]) >= r0 for j in range(i)):
                    pos[i] = p
                    break
        return pos

    def encode_cube(pos: np.ndarray, yaw: float, tilt: float) -> np.ndarray:
        cy, sy = math.cos(yaw), math.sin(yaw)
        qw = math.cos(0.5 * yaw) * math.cos(0.5 * tilt)
        qx = math.sin(0.5 * tilt)
        qy = math.sin(0.5 * tilt) * math.sin(0.5 * yaw)
        qz = math.sin(0.5 * yaw) * math.cos(0.5 * tilt)
        return np.array([pos[0], pos[1], pos[2], qw, qx, qy, qz, cy, sy], dtype=np.float32)

    cursor = 0
    for _ in range(n_episodes):
        ep_start = cursor
        pos = sample_non_overlapping_pos()
        yaws = rng.uniform(-math.pi, math.pi, size=n_cubes).astype(np.float32)
        tilts = rng.uniform(-0.1, 0.1, size=n_cubes).astype(np.float32)
        agent = rng.normal(0.0, 0.5, size=d_agent).astype(np.float32)

        t = 0
        while t < ep_len:
            c_idx = int(rng.integers(0, n_cubes))
            target_xy = None
            for _try in range(200):
                cand = rng.uniform(lo, hi, size=2).astype(np.float32)
                ok = True
                for other in range(n_cubes):
                    if other == c_idx:
                        continue
                    for alpha in np.linspace(0.0, 1.0, 9):
                        pt = (1.0 - alpha) * pos[c_idx, :2] + alpha * cand
                        if np.linalg.norm(pt - pos[other, :2]) < r0:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    target_xy = cand
                    break
            move_len = min(20, ep_len - t)
            start_xy = pos[c_idx, :2].copy()
            start_yaw = float(yaws[c_idx])
            target_yaw = start_yaw + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 1.5))
            start_tilt = float(tilts[c_idx])
            target_tilt = float(rng.uniform(-0.12, 0.12))
            for step in range(move_len):
                frac = (step + 1) / float(max(move_len, 1))
                agent = 0.85 * agent + rng.normal(0.0, 0.25, size=d_agent).astype(np.float32)
                if target_xy is not None:
                    pos[c_idx, :2] = (1.0 - frac) * start_xy + frac * target_xy
                    pos[c_idx, 2] = 0.2 + 2.2 * math.sin(math.pi * frac)
                    yaws[c_idx] = (1.0 - frac) * start_yaw + frac * target_yaw
                    tilts[c_idx] = (1.0 - frac) * start_tilt + frac * target_tilt
                row = np.zeros(d_obs, dtype=np.float32)
                row[:d_agent] = agent
                for ci in range(n_cubes):
                    row[d_agent + ci * d_cube : d_agent + (ci + 1) * d_cube] = encode_cube(
                        pos[ci], float(yaws[ci]), float(tilts[ci])
                    )
                obs[cursor] = row
                cursor += 1
                t += 1
        slices.append((ep_start, cursor))

    meta = {
        "d_agent": d_agent,
        "d_cube": d_cube,
        "n_cubes": n_cubes,
        "r0": r0,
        "true_entities": [list(range(d_agent + i * d_cube, d_agent + (i + 1) * d_cube)) for i in range(n_cubes)],
    }
    return obs, slices, meta


def generate_synthetic_lights_out(
    rows: int = 4,
    cols: int = 5,
    n_episodes: int = 240,
    ep_len: int = 120,
    d_agent: int = 19,
    d_per_button: int = 4,
    seed: int = 101,
) -> Tuple[np.ndarray, List[Tuple[int, int]], Dict]:
    """Coupled XOR Lights-Out (4x5 -> d_s = 19 + 20*4 = 99)."""
    rng = np.random.default_rng(seed)
    n_btn = rows * cols
    d_obs = d_agent + n_btn * d_per_button
    a_mat = lights_out_adjacency_gf2(rows, cols)

    obs = np.zeros((n_episodes * ep_len, d_obs), dtype=np.float32)
    slices: List[Tuple[int, int]] = []
    cursor = 0

    for _ in range(n_episodes):
        ep_start = cursor
        init_presses = rng.integers(0, 2, size=n_btn)
        state = (a_mat @ init_presses) % 2
        agent = rng.normal(0.0, 0.3, size=d_agent).astype(np.float32)

        for t in range(ep_len):
            agent = 0.85 * agent + rng.normal(0.0, 0.25, size=d_agent).astype(np.float32)
            if t > 0 and (t % 20 == 10):
                b_press = int(rng.integers(0, n_btn))
                state = (state + a_mat[:, b_press]) % 2
            row = np.zeros(d_obs, dtype=np.float32)
            row[:d_agent] = agent
            for bi in range(n_btn):
                s_val = float(state[bi])
                base = d_agent + bi * d_per_button
                row[base + 0] = 1.0 - s_val
                row[base + 1] = s_val
                row[base + 2] = 2.0 * s_val - 1.0
                row[base + 3] = 0.5 * s_val + 0.25
            obs[cursor] = row
            cursor += 1
        slices.append((ep_start, cursor))

    meta = {
        "rows": rows,
        "cols": cols,
        "n_btn": n_btn,
        "d_agent": d_agent,
        "d_per_button": d_per_button,
        "a_mat": a_mat,
        "true_entities": [list(range(d_agent + i * d_per_button, d_agent + (i + 1) * d_per_button)) for i in range(n_btn)],
    }
    return obs, slices, meta


def compute_entity_ari(discovered_entities: List[List[int]], true_entities: List[List[int]], env_dims: List[int]) -> float:
    dim_to_true = {d: cid for cid, dims in enumerate(true_entities) for d in dims}
    dim_to_pred = {d: cid for cid, dims in enumerate(discovered_entities) for d in dims}
    all_dims = sorted(set(dim_to_true.keys()) | set(env_dims))
    y_true = [dim_to_true.get(d, -1) for d in all_dims]
    y_pred = [dim_to_pred.get(d, -2) for d in all_dims]
    return adjusted_rand_index(y_true, y_pred)


def test_1_unsupervised_jaccard_entity_and_cross_discovery(seed: int = 101) -> Dict:
    # A: 4-cube arena (d_s = 46)
    obs_c, slices_c, meta_c = generate_synthetic_4cube_arena(seed=seed)
    disc_c = discover_co_movement_structure(
        obs_c, slices_c, k_values=(20,), n_segments=12000, bucket_size=2048, seed=seed
    )
    ari_c = compute_entity_ari(disc_c.entities, meta_c["true_entities"], disc_c.env_dims)

    # B: 4x5 Lights-Out (d_s = 99)
    obs_p, slices_p, meta_p = generate_synthetic_lights_out(rows=4, cols=5, seed=seed)
    disc_p = discover_co_movement_structure(
        obs_p, slices_p, k_values=(20,), n_segments=12000, bucket_size=2048,
        clustering_mode="jaccard", seed=seed
    )
    disc_p_asym = discover_co_movement_structure(
        obs_p, slices_p, k_values=(20,), n_segments=12000, bucket_size=512,
        clustering_mode="asymmetric", asym_thresh=0.62, seed=seed
    )
    ari_p = compute_entity_ari(disc_p.entities, meta_p["true_entities"], disc_p.env_dims)
    ari_p_asym = compute_entity_ari(disc_p_asym.entities, meta_p["true_entities"], disc_p_asym.env_dims)

    cross_sizes = []
    for b in disc_p.buckets.values():
        cross_sizes.extend(b["active_entities"].sum(axis=1).tolist())
    unique_cross_sizes = sorted(set(int(x) for x in cross_sizes))
    has_5_button_cross = 5 in unique_cross_sizes and all(s in (3, 4, 5) for s in unique_cross_sizes)

    passed = (
        abs(ari_c - 1.0) < 1e-9
        and len(disc_c.entities) == 4
        and len(disc_c.excl_pairs) == 6
        and abs(ari_p - 1.0) < 1e-9
        and len(disc_p.entities) == 20
        and len(disc_p.excl_pairs) == 0
        and has_5_button_cross
        and ari_p_asym < 1.0
    )
    return {
        "passed": bool(passed),
        "cube4": {
            "obs_dim": disc_c.obs_dim,
            "n_agent_dims": len(disc_c.agent_dims),
            "n_entities": len(disc_c.entities),
            "ari": ari_c,
            "n_excl_pairs": len(disc_c.excl_pairs),
            "expected_excl_pairs": 6,
            "excl_ratios": disc_c.excl_ratios,
            "learned_radii": {f"{a}_{b}": round(r, 4) for (a, b), r in disc_c.excl_radii.items()},
            "true_r0": meta_c["r0"],
        },
        "lights_out_4x5": {
            "obs_dim": disc_p.obs_dim,
            "n_agent_dims": len(disc_p.agent_dims),
            "n_entities_jaccard": len(disc_p.entities),
            "ari_jaccard": ari_p,
            "n_entities_asymmetric": len(disc_p_asym.entities),
            "ari_asymmetric": ari_p_asym,
            "n_excl_pairs": len(disc_p.excl_pairs),
            "expected_excl_pairs": 0,
            "discovered_cross_sizes": unique_cross_sizes,
            "has_exact_3_4_5_crosses": has_5_button_cross,
        },
    }


def test_2_coset_parity_preservation_and_naive_violation(seed: int = 101) -> Dict:
    rng = np.random.default_rng(seed)
    device = torch.device("cpu")
    results = {}

    for name, (rows, cols) in (("lights_out_4x4", (4, 4)), ("lights_out_4x5", (4, 5))):
        obs, slices, meta = generate_synthetic_lights_out(rows=rows, cols=cols, seed=seed)
        a_mat = meta["a_mat"]
        rank, h_basis = gf2_nullspace(a_mat)
        nullity = h_basis.shape[0]
        disc = discover_co_movement_structure(
            obs, slices, k_values=(20,), n_segments=12000, bucket_size=4096, seed=seed
        )
        # P0-1/P0-2: Single-endpoint K_ret=1 alternating fwd/bwd (zero 8D joint collapse!)
        index = SupportGraftedIndex(disc, device=device, use_collision_gate=True, retrieval_mode="alt_fwd_bwd")

        n_q = 10000
        d_agent = meta["d_agent"]
        d_pb = meta["d_per_button"]
        n_btn = rows * cols

        idx_s = rng.integers(0, len(obs), size=n_q)
        idx_g = rng.integers(0, len(obs), size=n_q)
        s_np = obs[idx_s]
        g_np = obs[idx_g]

        def extract_bits(arr: np.ndarray) -> np.ndarray:
            cols_idx = [d_agent + bi * d_pb + 1 for bi in range(n_btn)]
            return (arr[:, cols_idx] > 0.5).astype(np.int64)

        s_bits = extract_bits(s_np)
        g_bits = extract_bits(g_np)

        sg_coset_violations = 0
        sg_invalid_transitions = 0
        sg_total = 0
        valid_cross_set = set(tuple(a_mat[:, b].tolist()) for b in range(n_btn))

        bs = 1000
        for i0 in range(0, n_q, bs):
            i1 = min(i0 + bs, n_q)
            out = index.query_and_graft(
                torch.tensor(s_np[i0:i1], dtype=torch.float32),
                torch.tensor(g_np[i0:i1], dtype=torch.float32),
            )
            u0 = out["u0_tilde"].numpy()
            uk = out["uk_tilde"].numpy()
            val = out["valid"].numpy()
            is_bwd = out["is_bwd"].numpy()
            if not np.any(val):
                continue
            b0 = extract_bits(u0[val])
            bk = extract_bits(uk[val])
            ref_b = np.where(is_bwd[val, None], g_bits[i0:i1][val], s_bits[i0:i1][val])
            if nullity > 0:
                p_ref = (ref_b @ h_basis.T) % 2
                p0 = (b0 @ h_basis.T) % 2
                pk = (bk @ h_basis.T) % 2
                bad = np.any(p0 != p_ref, axis=1) | np.any(pk != p_ref, axis=1)
                sg_coset_violations += int(bad.sum())
            deltas = b0 ^ bk
            for row_d in deltas:
                if any(row_d) and (tuple(row_d.tolist()) not in valid_cross_set):
                    sg_invalid_transitions += 1
            sg_total += int(val.sum())

        # Naive Coord-Splice
        naive_coset_violations = 0
        naive_invalid_1press = 0
        naive_checked = 0
        for i in range(n_q):
            diff_btns = np.flatnonzero(s_bits[i] != g_bits[i])
            if len(diff_btns) == 0:
                continue
            pick = int(rng.choice(diff_btns))
            w_bits = s_bits[i].copy()
            w_bits[pick] = g_bits[i, pick]
            naive_checked += 1
            if nullity > 0:
                if np.any(((w_bits @ h_basis.T) % 2) != ((s_bits[i] @ h_basis.T) % 2)):
                    naive_coset_violations += 1
            if tuple((w_bits ^ s_bits[i]).tolist()) not in valid_cross_set:
                naive_invalid_1press += 1

        results[name] = {
            "rank": rank,
            "nullity": nullity,
            "sg_total_bridges": sg_total,
            "sg_coset_violation_rate": sg_coset_violations / max(sg_total, 1),
            "sg_invalid_cross_rate": sg_invalid_transitions / max(sg_total, 1),
            "naive_checked": naive_checked,
            "naive_coset_violation_rate": naive_coset_violations / max(naive_checked, 1),
            "naive_invalid_1press_rate": naive_invalid_1press / max(naive_checked, 1),
        }

    r44 = results["lights_out_4x4"]
    r45 = results["lights_out_4x5"]
    passed = (
        r44["nullity"] == 4
        and r44["sg_coset_violation_rate"] == 0.0
        and r44["sg_invalid_cross_rate"] == 0.0
        and r44["naive_coset_violation_rate"] > 0.50
        and r45["sg_invalid_cross_rate"] == 0.0
        and r45["naive_invalid_1press_rate"] > 0.50
    )
    return {"passed": bool(passed), **results}


def test_3_pairwise_collision_gate_precision_recall(seed: int = 101) -> Dict:
    rng = np.random.default_rng(seed)
    obs_c, slices_c, meta_c = generate_synthetic_4cube_arena(n_episodes=300, ep_len=120, r0=0.56, seed=seed)
    disc_c = discover_co_movement_structure(
        obs_c, slices_c, k_values=(20,), n_segments=15000, bucket_size=2048, seed=seed
    )
    index = SupportGraftedIndex(disc_c, device=torch.device("cpu"), use_collision_gate=True)

    d_agent = meta_c["d_agent"]
    d_cube = meta_c["d_cube"]
    n_cubes = meta_c["n_cubes"]
    r0 = meta_c["r0"]

    if len(disc_c.entities) != n_cubes:
        return {"passed": False, "reason": f"discovered {len(disc_c.entities)} != {n_cubes}"}

    ent_to_cube = {e_idx: (dims[0] - d_agent) // d_cube for e_idx, dims in enumerate(disc_c.entities)}

    def make_batch(n: int, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
        ck_l, act_l = [], []
        while len(ck_l) < n:
            base = obs_c[int(rng.integers(0, len(obs_c)))].copy()
            e_mov = int(rng.integers(0, n_cubes))
            c_mov = ent_to_cube[e_mov]
            others = [e for e in range(n_cubes) if e != e_mov]
            e_obs = int(rng.choice(others))
            c_obs = ent_to_cube[e_obs]

            obs_pos = base[d_agent + c_obs * d_cube : d_agent + c_obs * d_cube + 3].copy()
            all_other_pos = [
                base[d_agent + ent_to_cube[e] * d_cube : d_agent + ent_to_cube[e] * d_cube + 3].copy()
                for e in others
            ]

            ck = np.repeat(base[None, :], 5, axis=0)
            s_c = d_agent + c_mov * d_cube

            if mode == "endpoint_collision":
                ang = rng.uniform(0, 2 * math.pi)
                rad = rng.uniform(0.0, 0.55 * r0)
                p_end = np.array([
                    np.clip(obs_pos[0] + rad * math.cos(ang), -1.9, 1.9),
                    np.clip(obs_pos[1] + rad * math.sin(ang), -1.9, 1.9),
                    obs_pos[2],
                ], dtype=np.float32)
                p_start = base[s_c : s_c + 3].copy()
                for t_i, alpha in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
                    ck[t_i, s_c : s_c + 3] = (1.0 - alpha) * p_start + alpha * p_end
            elif mode == "midpoint_passthrough":
                ang = rng.uniform(0, 2 * math.pi)
                direction = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float32)
                p_start = obs_pos - 1.6 * r0 * direction
                p_end = obs_pos + 1.6 * r0 * direction
                if np.any(np.abs(p_start[:2]) > 1.95) or np.any(np.abs(p_end[:2]) > 1.95):
                    continue
                for t_i, alpha in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
                    ck[t_i, s_c : s_c + 3] = (1.0 - alpha) * p_start + alpha * p_end
            else:  # valid collision-free (stationary cubes resting on table, all 5 checkpoints >= 1.15 * r0 clear)
                for e_o in others:
                    co = ent_to_cube[e_o]
                    base[d_agent + co * d_cube + 2] = 0.2
                ck = np.repeat(base[None, :], 5, axis=0)
                all_other_pos = [
                    base[d_agent + ent_to_cube[e] * d_cube : d_agent + ent_to_cube[e] * d_cube + 3].copy()
                    for e in others
                ]
                p_start = np.array([rng.uniform(-1.85, 1.85), rng.uniform(-1.85, 1.85), 0.2], dtype=np.float32)
                p_end = np.array([rng.uniform(-1.85, 1.85), rng.uniform(-1.85, 1.85), 0.2], dtype=np.float32)
                ok = True
                for t_i, alpha in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
                    pt = (1.0 - alpha) * p_start + alpha * p_end
                    pt[2] = 0.2 + 1.5 * math.sin(math.pi * alpha)
                    ck[t_i, s_c : s_c + 3] = pt
                    for op in all_other_pos:
                        if np.linalg.norm(pt - op) < 1.15 * r0:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    continue

            act = np.zeros(n_cubes, dtype=bool)
            act[e_mov] = True
            ck_l.append(ck)
            act_l.append(act)

        return (
            torch.tensor(np.asarray(ck_l), dtype=torch.float32),
            torch.tensor(np.asarray(act_l), dtype=torch.bool),
        )

    ep_ok = index.check_collision_gate(*make_batch(1000, "endpoint_collision"))
    mid_ok = index.check_collision_gate(*make_batch(1000, "midpoint_passthrough"))
    val_ok = index.check_collision_gate(*make_batch(2000, "valid"))

    ep_reject = float((~ep_ok).float().mean().item())
    mid_reject = float((~mid_ok).float().mean().item())
    overall_reject = 0.5 * (ep_reject + mid_reject)
    valid_retain = float(val_ok.float().mean().item())

    passed = (overall_reject >= 0.98) and (valid_retain >= 0.95) and (len(disc_c.excl_pairs) == 6)
    return {
        "passed": bool(passed),
        "n_excl_pairs": len(disc_c.excl_pairs),
        "endpoint_collision_rejection_rate": ep_reject,
        "midpoint_passthrough_rejection_rate": mid_reject,
        "overall_collision_rejection_rate": overall_reject,
        "valid_bridge_retention_rate": valid_retain,
    }


def test_4_exact_triangle_validity_and_zero_overestimation(gamma: float = 0.95) -> Dict:
    """Exact tabular multi-entity shortest-path graph (2 entities on a 6-node RING with exclusion).

    On a 6-node ring (strongly connected, swap-capable!), states = {(a, b) : a != b} (30 states),
    finite diameter T = 6. Verify T_SG starting from S^(0)(s, g) = I[s == g] satisfies:
      (1) S^(t) <= S* + 1e-6 at EVERY iteration t,
      (2) max |S^(t) - S*| < 1e-4 within <= 2 * ceil(log2 T) iterations.
    """
    n_pos = 6
    states = [(a, b) for a in range(n_pos) for b in range(n_pos) if a != b]
    s2i = {s: i for i, s in enumerate(states)}
    n_s = len(states)

    adj: List[List[int]] = [[] for _ in range(n_s)]
    realized_segments: List[Tuple[int, int, int]] = []
    for i, (a, b) in enumerate(states):
        for da in (-1, 1):
            na = (a + da) % n_pos
            if na != b:
                adj[i].append(s2i[(na, b)])
                realized_segments.append((0, a, na))
        for db in (-1, 1):
            nb = (b + db) % n_pos
            if nb != a:
                adj[i].append(s2i[(a, nb)])
                realized_segments.append((1, b, nb))
    realized_segments = sorted(set(realized_segments))

    dist = np.full((n_s, n_s), 10**9, dtype=np.int64)
    for src in range(n_s):
        dist[src, src] = 0
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[src, v] > dist[src, u] + 1:
                    dist[src, v] = dist[src, u] + 1
                    q.append(v)
    t_diam = int(dist.max())
    assert t_diam < 100, f"Graph not strongly connected: diameter={t_diam}"
    s_star = np.power(gamma, dist.astype(np.float64))

    e_mat = np.zeros((n_s, n_s), dtype=np.float64)
    for i, (a, b) in enumerate(states):
        for ent, u0, u1 in realized_segments:
            if ent == 0 and a == u0 and u1 != b:
                e_mat[i, s2i[(u1, b)]] = gamma
            elif ent == 1 and b == u0 and u1 != a:
                e_mat[i, s2i[(a, u1)]] = gamma

    max_allowed_iters = 2 * math.ceil(math.log2(max(t_diam, 2)))
    s_cur = np.eye(n_s, dtype=np.float64)
    max_overest = 0.0
    converged_iter = None
    final_err = float(np.max(np.abs(s_cur - s_star)))

    for it in range(1, max_allowed_iters + 1):
        m1 = np.max(s_cur[:, :, None] * e_mat[None, :, :], axis=1)
        b_graft = np.max(m1[:, :, None] * s_cur[None, :, :], axis=1)
        b_trans = np.max(s_cur[:, :, None] * s_cur[None, :, :], axis=1)
        s_next = np.maximum(s_cur, np.maximum(b_graft, b_trans))
        max_overest = max(max_overest, float(np.max(s_next - s_star)))
        s_cur = s_next
        final_err = float(np.max(np.abs(s_cur - s_star)))
        if final_err < 1e-4 and converged_iter is None:
            converged_iter = it

    passed = (
        max_overest <= 1e-6
        and converged_iter is not None
        and converged_iter <= max_allowed_iters
        and final_err < 1e-4
    )
    return {
        "passed": bool(passed),
        "n_states": n_s,
        "diameter_T": t_diam,
        "max_allowed_iters": max_allowed_iters,
        "converged_iter": converged_iter,
        "max_overestimation": max_overest,
        "final_max_abs_err": final_err,
    }


def diagnose_real_ogbench_datasets(data_dir: str, seed: int = 101, suffix: str = "") -> Dict:
    """P0-1 5-min Real OGBench .npz Physical Health Audit (zero oracles!)."""
    out = {}
    targets = [
        ("cube-triple-play-v0", "cube", 3),
        ("puzzle-4x5-play-v0", "puzzle", 20),
        ("puzzle-4x6-play-v0", "puzzle", 24),
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for name, kind, n_obj in targets:
        p = Path(data_dir) / f"{name}{suffix}.npz"
        if not p.exists():
            out[name] = {"status": "missing", "path": str(p)}
            continue
        t0 = time.time()
        npz = np.load(p)
        obs = npz["observations"].astype(np.float32)
        actions = npz["actions"].astype(np.float32) if "actions" in npz else None
        terminals = npz["terminals"] if "terminals" in npz else None
        valids = npz["valids"] if "valids" in npz else None
        slices = extract_episode_slices(len(obs), terminals=terminals, valids=valids)

        disc = discover_co_movement_structure(
            obs,
            slices,
            actions=actions,
            k_values=(25,),
            n_segments=30000,
            eta_disc=0.002,
            agent_freq_thresh=0.65,
            action_r2_thresh=0.50,
            jaccard_thresh=0.85,
            bucket_size=4096,
            excl_ratio_thresh=1.80,
            seed=seed,
        )
        disc_asym = discover_co_movement_structure(
            obs,
            slices,
            actions=actions,
            k_values=(25,),
            n_segments=20000,
            eta_disc=0.002,
            agent_freq_thresh=0.65,
            action_r2_thresh=0.50,
            asym_thresh=0.65,
            clustering_mode="asymmetric",
            bucket_size=256,
            seed=seed,
        )
        elapsed = time.time() - t0

        # Diagnostic-only ground-truth evaluation (NEVER used by SG-TRL)
        true_agent = list(range(19))
        agent_exact = (disc.agent_dims == true_agent)
        if kind == "cube":
            true_entities = [list(range(19 + i * 9, 19 + (i + 1) * 9)) for i in range(n_obj)]
            ari_gt = compute_entity_ari(disc.entities, true_entities, disc.env_dims)
            ari_asym = compute_entity_ari(disc_asym.entities, true_entities, disc_asym.env_dims)
            gt_info = {"ari_vs_cube_gt": ari_gt, "ari_asymmetric": ari_asym}
        else:
            true_split = []
            for i in range(n_obj):
                base = 19 + i * 4
                true_split.append([base, base + 1])
                true_split.append([base + 2, base + 3])
            ari_split = compute_entity_ari(disc.entities, true_split, disc.env_dims)
            ari_asym = compute_entity_ari(disc_asym.entities, true_split, disc_asym.env_dims)
            gt_info = {"ari_vs_split_state_phys": ari_split, "ari_asymmetric": ari_asym}

        # Test K_ret=1 single-endpoint retrieval & 5-checkpoint gate on 1024 real (s, g) queries
        rng = np.random.default_rng(seed + 17)
        idx_s = rng.integers(0, len(obs), size=1024)
        idx_g = rng.integers(0, len(obs), size=1024)
        s_t = torch.tensor(obs[idx_s], dtype=torch.float32, device=device)
        g_t = torch.tensor(obs[idx_g], dtype=torch.float32, device=device)

        idx_gpu = SupportGraftedIndex(disc, device=device, use_collision_gate=True, retrieval_mode="alt_fwd_bwd")
        q_out = idx_gpu.query_and_graft(s_t, g_t)
        valid_rate = float(q_out["valid"].float().mean().item())
        err_vals = q_out["match_err"][q_out["valid"]]
        med_err = float(err_vals.median().item()) if err_vals.numel() > 0 else float("nan")
        p90_err = float(torch.quantile(err_vals, 0.90).item()) if err_vals.numel() > 0 else float("nan")

        # For cube, also compute exact physical cm nearest-neighbor error on active entity positions!
        cube_cm_diag = {}
        if kind == "cube" and len(disc.entities) == 3:
            u0_g = q_out["u0_tilde"].cpu().numpy()
            uk_g = q_out["uk_tilde"].cpu().numpy()
            val_np = q_out["valid"].cpu().numpy()
            is_bwd = q_out["is_bwd"].cpu().numpy()
            s_np = obs[idx_s]
            g_np = obs[idx_g]
            cm_errs = []
            for i in range(1024):
                if not val_np[i]:
                    continue
                # Measure pos error on the grafted anchor (fwd: s vs u0_tilde; bwd: g vs uk_tilde)
                ref = g_np[i] if is_bwd[i] else s_np[i]
                cand = uk_g[i] if is_bwd[i] else u0_g[i]
                # Active cube pos errors (in cm: obs_pos / 10 * 100 = obs_pos * 10)
                act_ents = np.flatnonzero(q_out["active_ent"][i].cpu().numpy())
                if len(act_ents) > 0:
                    e0 = int(act_ents[0])
                    pd = disc.entity_pos_dims[e0]
                    cm_errs.append(float(np.linalg.norm(ref[pd] - cand[pd]) * 10.0))
            if cm_errs:
                cube_cm_diag = {
                    "single_end_pos_err_med_cm": round(float(np.median(cm_errs)), 3),
                    "single_end_pos_err_p90_cm": round(float(np.percentile(cm_errs, 90)), 3),
                    "learned_excl_radii_cm": {f"{a}_{b}": round(r * 10.0, 2) for (a, b), r in disc.excl_radii.items()},
                    "ee_excl_radii_cm": {str(k): round(v * 10.0, 2) for k, v in disc.ee_excl_radii.items()},
                    "gravity_detected_entities": {
                        str(k): {"z_dim": v[0], "z_table": round(v[1], 3), "xy_dims": v[2]}
                        for k, v in disc.gravity_info.items()
                    },
                }

        out[name] = {
            "status": "ok",
            "n_steps": int(len(obs)),
            "n_episodes": len(slices),
            "obs_dim": int(obs.shape[1]),
            "discovery_time_s": round(elapsed, 2),
            "agent_dims": disc.agent_dims,
            "agent_exact_19_of_19": agent_exact,
            "agent_ee_dims": disc.agent_ee_dims,
            "n_entities_jaccard": len(disc.entities),
            "n_entities_asymmetric": len(disc_asym.entities),
            "n_excl_pairs": len(disc.excl_pairs),
            "excl_pairs": [list(pair) for pair in disc.excl_pairs],
            "valid_bridge_rate": round(valid_rate, 4),
            "median_match_err_norm": round(med_err, 4),
            "p90_match_err_norm": round(p90_err, 4),
            **gt_info,
            **cube_cm_diag,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--ogbench-dir", type=str, default="")
    parser.add_argument("--ogbench-suffix", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    enforce_strict_fp32(args.seed)
    t0 = time.time()
    r1 = test_1_unsupervised_jaccard_entity_and_cross_discovery(args.seed)
    r2 = test_2_coset_parity_preservation_and_naive_violation(args.seed)
    r3 = test_3_pairwise_collision_gate_precision_recall(args.seed)
    r4 = test_4_exact_triangle_validity_and_zero_overestimation()

    all_passed = r1["passed"] and r2["passed"] and r3["passed"] and r4["passed"]
    payload = {
        "idea_id": "AR101-07",
        "version": "v2_ext_review_36_p0_patched",
        "fp32_strict": True,
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "all_4_pre_gpu_assertions_passed": all_passed,
        "assertions": {
            "1_unsupervised_jaccard_entity_and_cross_discovery": r1,
            "2_coset_parity_preservation_and_naive_violation": r2,
            "3_pairwise_collision_gate_precision_recall": r3,
            "4_exact_triangle_validity_and_zero_overestimation": r4,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    if args.ogbench_dir:
        payload["real_ogbench_discovery"] = diagnose_real_ogbench_datasets(
            args.ogbench_dir, seed=args.seed, suffix=args.ogbench_suffix
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_p.replace(out_p)
    print(json.dumps({
        "all_4_passed": all_passed,
        "a1": r1["passed"],
        "a2": r2["passed"],
        "a3": r3["passed"],
        "a4": r4["passed"],
        "ogbench_summary": {
            k: {
                "agent_19_19": v.get("agent_exact_19_of_19"),
                "n_ent": v.get("n_entities_jaccard"),
                "n_excl": v.get("n_excl_pairs"),
                "valid_rate": v.get("valid_bridge_rate"),
                "med_err": v.get("median_match_err_norm"),
                "cm_med": v.get("single_end_pos_err_med_cm"),
            }
            for k, v in payload.get("real_ogbench_discovery", {}).items()
        },
        "out": str(out_p),
    }, indent=2))
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
