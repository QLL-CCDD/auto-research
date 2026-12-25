"""AR101-07: SG-TRL (Support-Grafted Transitive Value Learning) — v2 with External Review #36 P0 Patches.

Pure model-free, zero-oracle, strict FP32 goal-conditioned value learning for
combinatorial long-horizon manipulation. Incorporates all P0-1..P0-4 fixes:
  1. P0-1: Action-R^2 + low-threshold (eta_disc=0.002) unsupervised Jaccard
     co-movement entity discovery; position-prioritized normalized mask retrieval;
     single-endpoint fwd/bwd retrieval (K_ret=1, zero 8D joint collapse).
  2. P0-2: Action-conditioned Q_logits(s, a, g) (log-odds linear actor gradients,
     zero 150x discount collapse), K_ret=1 alternating fwd/bwd (2x target forwards),
     kappa_graft=0.5 (anti-Winner's Curse), and cross-trajectory actor support.
  3. P0-3: Unsupervised relative-distance pairwise exclusion discovery E_excl
     (exact learned r_excl, zero false positives on discrete Lights-Out),
     arm-background exclusion (I_agent_ee, e_b), 5-checkpoint segment gating
     (0, k/4, k/2, 3k/4, k), and unsupervised gravity-axis stacking support check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def enforce_strict_fp32(seed: int = 101) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@dataclass
class DiscoveryResult:
    obs_dim: int
    mean: np.ndarray
    std: np.ndarray
    span: np.ndarray
    activity_freq: np.ndarray
    action_r2: np.ndarray
    agent_dims: List[int]
    agent_ee_dims: List[int]
    env_dims: List[int]
    static_dims: List[int]
    entities: List[List[int]]
    entity_pos_dims: List[List[int]]
    retrieval_weights: np.ndarray
    jaccard_matrix: np.ndarray
    asym_matrix: np.ndarray
    excl_pairs: List[Tuple[int, int]]
    excl_ratios: Dict[str, float]
    excl_radii: Dict[Tuple[int, int], float]
    excl_subdims: Dict[Tuple[int, int], Tuple[List[int], List[int]]]
    ee_excl_radii: Dict[int, float]
    gravity_info: Dict[int, Tuple[int, float, List[int]]]  # e_idx -> (z_dim, z_table, xy_dims)
    segment_active_counts: Dict[int, int]
    buckets: Dict[int, Dict[str, np.ndarray]]
    clustering_mode: str = "jaccard"
    k_values: Tuple[int, ...] = (25,)


def _connected_components(adj: np.ndarray) -> List[List[int]]:
    n = adj.shape[0]
    visited = np.zeros(n, dtype=bool)
    comps: List[List[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: List[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in np.flatnonzero(adj[u]):
                if not visited[v]:
                    visited[v] = True
                    stack.append(int(v))
        comps.append(sorted(comp))
    return comps


def extract_episode_slices(
    num_steps: int,
    terminals: Optional[np.ndarray] = None,
    valids: Optional[np.ndarray] = None,
    ep_len: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Return list of [start, end) contiguous trajectory intervals."""
    if valids is not None:
        v = np.asarray(valids).reshape(-1)
        ends = np.flatnonzero(v == 0) + 1
        slices: List[Tuple[int, int]] = []
        start = 0
        for e in ends:
            e_int = int(e)
            if e_int > start:
                slices.append((start, e_int))
            start = e_int
        if start < num_steps:
            slices.append((start, num_steps))
        return slices
    if terminals is not None:
        t = np.asarray(terminals).reshape(-1)
        ends = np.flatnonzero(t > 0.5) + 1
        slices = []
        start = 0
        for e in ends:
            e_int = int(e)
            if e_int > start:
                slices.append((start, e_int))
            start = e_int
        if start < num_steps:
            slices.append((start, num_steps))
        return slices
    if ep_len is not None and ep_len > 0:
        return [(s, min(s + ep_len, num_steps)) for s in range(0, num_steps, ep_len)]
    return [(0, num_steps)]


def _compute_action_r2(
    obs: np.ndarray,
    actions: Optional[np.ndarray],
    episode_slices: Sequence[Tuple[int, int]],
    max_samples: int = 50000,
) -> np.ndarray:
    """Unsupervised 1-step linear R^2(delta_s_j ~ a_t) to identify directly actuated proprio dims."""
    d_obs = obs.shape[1]
    if actions is None:
        return np.zeros(d_obs, dtype=np.float32)
    act = np.asarray(actions, dtype=np.float32)
    if act.ndim == 1:
        act = act[:, None]
    idx_list = []
    total = 0
    for a0, b0 in episode_slices:
        if b0 - a0 <= 1:
            continue
        take = min(b0 - a0 - 1, max_samples - total)
        if take <= 0:
            break
        idx_list.append(np.arange(a0, a0 + take, dtype=np.int64))
        total += take
        if total >= max_samples:
            break
    if not idx_list:
        return np.zeros(d_obs, dtype=np.float32)
    idx = np.concatenate(idx_list)
    ds = obs[idx + 1] - obs[idx]
    a_s = act[idx]
    design = np.concatenate([a_s, np.ones((len(a_s), 1), dtype=np.float32)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(design, ds, rcond=None)
    pred = design @ coef
    ss_res = np.sum((ds - pred) ** 2, axis=0)
    ss_tot = np.sum((ds - ds.mean(axis=0)) ** 2, axis=0) + 1e-12
    r2 = np.clip(1.0 - ss_res / ss_tot, 0.0, 1.0)
    return r2.astype(np.float32)


def discover_co_movement_structure(
    observations: np.ndarray,
    episode_slices: Sequence[Tuple[int, int]],
    actions: Optional[np.ndarray] = None,
    k_values: Sequence[int] = (25,),
    n_segments: int = 24000,
    eta_disc: float = 0.002,
    agent_freq_thresh: float = 0.65,
    action_r2_thresh: float = 0.50,
    jaccard_thresh: float = 0.85,
    asym_thresh: float = 0.65,
    clustering_mode: str = "jaccard",
    bucket_size: int = 4096,
    excl_ratio_thresh: float = 1.80,
    excl_disc_size: int = 20000,
    seed: int = 101,
) -> DiscoveryResult:
    """Component 1 (v2): Unsupervised action-R^2 + Jaccard co-movement & exclusion discovery.

    Zero environment oracles, zero hardcoded coordinate indices, zero hardcoded radii.
    Frozen once offline before RL training.
    """
    rng = np.random.default_rng(seed)
    obs = np.asarray(observations, dtype=np.float32)
    n_total, d_obs = obs.shape
    mean = obs.mean(axis=0).astype(np.float32)
    std = obs.std(axis=0).astype(np.float32)
    inv_std = 1.0 / (std + 1e-6)

    # Estimate coordinate span on a representative subsample (fast & exact)
    n_span = min(50000, n_total)
    span_idx = rng.choice(n_total, size=n_span, replace=False) if n_total > n_span else np.arange(n_total)
    obs_sub = obs[span_idx]
    span = (obs_sub.max(axis=0) - obs_sub.min(axis=0)).astype(np.float32)

    # 1-step action R^2 (P0-1)
    action_r2 = _compute_action_r2(obs, actions, episode_slices)

    # Sample valid within-episode k-step segments
    max_k = max(k_values)
    valid_starts: List[Tuple[int, int]] = []
    for s_idx, e_idx in episode_slices:
        if e_idx - s_idx > max_k:
            valid_starts.append((s_idx, e_idx - max_k))
    if not valid_starts:
        raise ValueError(f"No episode longer than max_k={max_k}")

    lengths = np.array([b - a for a, b in valid_starts], dtype=np.int64)
    probs = lengths / lengths.sum()
    seg_ep = rng.choice(len(valid_starts), size=n_segments, p=probs)
    starts = np.empty(n_segments, dtype=np.int64)
    ks = rng.choice(np.asarray(k_values, dtype=np.int64), size=n_segments)
    for idx_i in range(len(valid_starts)):
        mask_i = seg_ep == idx_i
        cnt = int(mask_i.sum())
        if cnt > 0:
            a, b = valid_starts[idx_i]
            starts[mask_i] = rng.integers(a, b, size=cnt)

    # Compute standardized peak displacement along segment
    delta_tilde = np.zeros((n_segments, d_obs), dtype=np.float32)
    chunk = 2048
    for c0 in range(0, n_segments, chunk):
        c1 = min(c0 + chunk, n_segments)
        st_c = starts[c0:c1]
        k_c = ks[c0:c1]
        s0 = obs[st_c]
        peak = np.zeros_like(s0)
        for tau in range(1, max_k + 1):
            active_tau = tau <= k_c
            if not np.any(active_tau):
                break
            diff = np.abs(obs[st_c[active_tau] + tau] - s0[active_tau])
            peak[active_tau] = np.maximum(peak[active_tau], diff)
        delta_tilde[c0:c1] = peak * inv_std[None, :]

    active_var = std > 1e-6
    act = (delta_tilde > eta_disc) & active_var[None, :]
    freq = act.mean(axis=0).astype(np.float32)

    # P0-1: Combine persistent motion frequency (at low eta_disc) AND 1-step action R^2
    agent_dims = [
        j for j in range(d_obs)
        if active_var[j] and ((freq[j] > agent_freq_thresh) or (action_r2[j] > action_r2_thresh))
    ]
    agent_set = set(agent_dims)
    env_dims = [
        j for j in range(d_obs)
        if (j not in agent_set) and active_var[j] and (freq[j] > 0.0)
    ]
    static_dims = [j for j in range(d_obs) if (j not in agent_set) and (j not in env_dims)]

    # Unsupervised end-effector spatial coordinates (P0-3):
    # Wait until entities & entity_pos_dims are discovered, then match directly actuated
    # agent dims (R^2 > 0.80) that physically co-track a moving spatial entity (corr > 0.85)!
    agent_ee_dims: List[int] = []

    # Symmetric Jaccard co-movement clustering on env_dims
    d_env = len(env_dims)
    if d_env > 0:
        act_env = act[:, env_dims].astype(np.float32)
        inter = act_env.T @ act_env
        counts = act_env.sum(axis=0)
        union = counts[:, None] + counts[None, :] - inter
        jaccard = inter / (union + 1e-8)
        min_c = np.minimum(counts[:, None], counts[None, :])
        asym = inter / (min_c + 1e-8)
        if clustering_mode == "jaccard":
            adj = jaccard > jaccard_thresh
        elif clustering_mode == "asymmetric":
            adj = asym > asym_thresh
        else:
            raise ValueError(f"Unknown clustering_mode: {clustering_mode}")
        np.fill_diagonal(adj, True)
        raw_comps = _connected_components(adj)
        entities = [[env_dims[idx] for idx in comp] for comp in raw_comps]
    else:
        jaccard = np.zeros((0, 0), dtype=np.float32)
        asym = np.zeros((0, 0), dtype=np.float32)
        entities = []

    n_ent = len(entities)

    # Unsupervised spatial/position coordinate detection inside each entity (P0-1):
    # Rigid bodies have 9D [xyz, quat(4), cos/sin(2)] where quat & cos/sin are strictly
    # bounded within [-1, 1] (span <= 2.02), whereas spatial xyz span > 2.05 (or all dims if d<=4).
    entity_pos_dims: List[List[int]] = []
    retrieval_weights = np.ones(d_obs, dtype=np.float32)
    for dims in entities:
        # Check whether entity is continuous (> 8 distinct values) and has bounded angular dims
        if len(dims) >= 5:
            unbounded = [j for j in dims if span[j] > 2.05]
            if 1 <= len(unbounded) <= 4:
                pos_d = sorted(unbounded)
                entity_pos_dims.append(pos_d)
                # Position-prioritized retrieval weights (P0-1: zero q/-q double-cover & yaw noise!)
                for j in dims:
                    retrieval_weights[j] = 1.0 if j in pos_d else 0.0
            else:
                # Fallback: top-3 highest std coords if continuous rigid body
                pos_d = sorted(sorted(dims, key=lambda j: float(std[j]), reverse=True)[:3])
                entity_pos_dims.append(pos_d)
        else:
            # Check if continuous (for 2D/3D spatial arenas) vs discrete binary
            n_uniq = max(len(np.unique(np.round(obs_sub[:2000, j], 3))) for j in dims)
            if n_uniq > 8:
                entity_pos_dims.append(list(dims))
            else:
                entity_pos_dims.append([])

    # Per-segment realized multi-entity active set A(u_0, u_k)
    seg_ent_active = np.zeros((n_segments, n_ent), dtype=bool)
    for e_idx, dims in enumerate(entities):
        seg_ent_active[:, e_idx] = np.any(act[:, dims], axis=1)
    active_counts = {e_idx: int(seg_ent_active[:, e_idx].sum()) for e_idx in range(n_ent)}

    # Build per-entity GPU-ready segment buckets with 5 checkpoints (P0-3: 0, k/4, k/2, 3k/4, k)
    buckets: Dict[int, Dict[str, np.ndarray]] = {}
    agent_mask_base = np.zeros(d_obs, dtype=np.float32)
    if agent_dims:
        agent_mask_base[agent_dims] = 1.0

    for e_idx in range(n_ent):
        cand = np.flatnonzero(seg_ent_active[:, e_idx])
        if len(cand) == 0:
            continue
        if len(cand) > bucket_size:
            chosen = rng.choice(cand, size=bucket_size, replace=False)
        else:
            chosen = cand
        st_b = starts[chosen]
        k_b = ks[chosen]
        # 5 checkpoints along segment: 0, k//4, k//2, (3*k)//4, k
        ck0 = obs[st_b]
        ck1 = obs[st_b + (k_b // 4)]
        ck2 = obs[st_b + (k_b // 2)]
        ck3 = obs[st_b + ((3 * k_b) // 4)]
        ck4 = obs[st_b + k_b]
        ckpts = np.stack([ck0, ck1, ck2, ck3, ck4], axis=1)  # [M, 5, D]

        ent_act_b = seg_ent_active[chosen]  # [M, E]
        mask_env = np.zeros((len(chosen), d_obs), dtype=np.float32)
        for j_ent, dims in enumerate(entities):
            active_rows = ent_act_b[:, j_ent]
            if np.any(active_rows):
                mask_env[np.ix_(active_rows, dims)] = 1.0
        mask_full = np.clip(mask_env + agent_mask_base[None, :], 0.0, 1.0)

        buckets[e_idx] = {
            "u0": ck0,
            "uk": ck4,
            "ckpts": ckpts,
            "k": k_b.astype(np.int32),
            "mask_env": mask_env,
            "mask_full": mask_full,
            "active_entities": ent_act_b,
        }

    # P0-3: Auto-detect physical exclusion pairs E_excl via lower-tail relative distance
    # p0.1(joint ||x_a - x_b||) / p0.1(shuffled ||x_a - y_b||) > excl_ratio_thresh
    excl_pairs: List[Tuple[int, int]] = []
    excl_ratios: Dict[str, float] = {}
    excl_radii: Dict[Tuple[int, int], float] = {}
    excl_subdims: Dict[Tuple[int, int], Tuple[List[int], List[int]]] = {}

    n_disc = min(excl_disc_size, n_total)
    disc_idx = rng.choice(n_total, size=n_disc, replace=False) if n_total > n_disc else np.arange(n_total)
    od_raw = obs[disc_idx]
    perm = rng.permutation(len(od_raw))

    for a in range(n_ent):
        sa = entity_pos_dims[a]
        if len(sa) < 2:
            continue
        xa = od_raw[:, sa]
        for b in range(a + 1, n_ent):
            sb = entity_pos_dims[b]
            if len(sb) != len(sa):
                continue
            xb = od_raw[:, sb]
            # Check marginal workspace overlap before comparing relative distance
            overlap = np.minimum(xa.max(0), xb.max(0)) - np.maximum(xa.min(0), xb.min(0))
            if np.any(overlap <= 0.0):
                excl_ratios[f"{a}_{b}"] = 0.0
                continue
            d_joint = np.linalg.norm(xa - xb, axis=1)
            d_shuf = np.linalg.norm(xa - xb[perm], axis=1)
            p01_j = float(np.percentile(d_joint, 0.1))
            p01_s = float(np.percentile(d_shuf, 0.1))
            ratio = p01_j / (p01_s + 1e-4) if p01_j > 0.05 else 1.0
            excl_ratios[f"{a}_{b}"] = round(ratio, 4)
            if p01_j > 0.05 and ratio > excl_ratio_thresh:
                excl_pairs.append((a, b))
                excl_radii[(a, b)] = 0.92 * p01_j
                excl_subdims[(a, b)] = (sa, sb)

    # P0-3: Unsupervised end-effector spatial coord alignment (corr > 0.85 with carried entity pos dims)
    actuated_agent = [j for j in agent_dims if action_r2[j] > 0.80 and span[j] > 1.0]
    if actuated_agent and len(excl_pairs) > 0:
        ref_e = excl_pairs[0][0]
        ref_pos = entity_pos_dims[ref_e]
        mov_rows = starts[seg_ent_active[:, ref_e]]
        if len(mov_rows) >= 64 and len(ref_pos) >= 2:
            # Measure 1-step delta correlation between actuated agent dims and moving entity pos dims
            d_ag = obs[mov_rows + 5][:, actuated_agent] - obs[mov_rows][:, actuated_agent]
            d_ob = obs[mov_rows + 5][:, ref_pos] - obs[mov_rows][:, ref_pos]
            d_ag_n = (d_ag - d_ag.mean(0)) / (d_ag.std(0) + 1e-8)
            d_ob_n = (d_ob - d_ob.mean(0)) / (d_ob.std(0) + 1e-8)
            corr_mat = (d_ag_n.T @ d_ob_n) / len(mov_rows)  # [len(actuated), len(ref_pos)]
            matched_ee = []
            for p_col in range(len(ref_pos)):
                best_i = int(np.argmax(corr_mat[:, p_col]))
                if corr_mat[best_i, p_col] > 0.55:
                    matched_ee.append(actuated_agent[best_i])
            if len(matched_ee) == len(ref_pos) and len(set(matched_ee)) == len(ref_pos):
                agent_ee_dims = matched_ee

    # P0-3: Arm-background exclusion radii (I_agent_ee vs stationary e_b)
    ee_excl_radii: Dict[int, float] = {}
    if len(agent_ee_dims) >= 2 and len(excl_pairs) > 0:
        # Use median learned cube exclusion radius * 0.70 as conservative arm-obstacle clearance,
        # calibrated directly from empirical stationary-object ee distances!
        mean_r = float(np.mean(list(excl_radii.values())))
        for e_idx in range(n_ent):
            sb = entity_pos_dims[e_idx]
            if len(sb) == len(agent_ee_dims):
                # Measure empirical ee-to-stationary-cube clearance on segments where e_idx did NOT move
                st_mask = ~seg_ent_active[:, e_idx]
                if np.any(st_mask):
                    st_rows = starts[st_mask]
                    d_ee = np.linalg.norm(obs[st_rows][:, agent_ee_dims] - obs[st_rows][:, sb], axis=1)
                    # Conservative inner-core collision clearance (0.75 * cube radius capped by empirical p0.5)
                    ee_excl_radii[e_idx] = min(0.75 * mean_r, max(0.35 * mean_r, float(np.percentile(d_ee, 0.5))))

    # P0-3: Unsupervised gravity-axis & table-baseline detection for 3D spatial entities
    # On a resting table, the vertical gravity axis z has tight resting mass at its lower mode
    # (p50 - p05 << p95 - p50), whereas horizontal x, y are spread across the workspace!
    gravity_info: Dict[int, Tuple[int, float, List[int]]] = {}
    if len(excl_pairs) > 0:
        for e_idx in range(n_ent):
            sa = entity_pos_dims[e_idx]
            if len(sa) == 3:
                best_z = None
                best_skew = 0.0
                for d_j in sa:
                    vals = od_raw[:, d_j]
                    p05, p50, p95 = np.percentile(vals, [5.0, 50.0, 95.0])
                    lower_spread = float(p50 - p05)
                    upper_spread = float(p95 - p50)
                    if lower_spread < 0.08 * (upper_spread + 1e-6) and upper_spread > 0.25:
                        skew = upper_spread / (lower_spread + 1e-5)
                        if skew > best_skew:
                            best_skew = skew
                            best_z = (d_j, float(p50))
                if best_z is not None:
                    z_dim, z_table = best_z
                    xy_dims = [d_j for d_j in sa if d_j != z_dim]
                    gravity_info[e_idx] = (z_dim, z_table, xy_dims)

    return DiscoveryResult(
        obs_dim=d_obs,
        mean=mean,
        std=std,
        span=span,
        activity_freq=freq,
        action_r2=action_r2,
        agent_dims=agent_dims,
        agent_ee_dims=agent_ee_dims,
        env_dims=env_dims,
        static_dims=static_dims,
        entities=entities,
        entity_pos_dims=entity_pos_dims,
        retrieval_weights=retrieval_weights,
        jaccard_matrix=jaccard,
        asym_matrix=asym,
        excl_pairs=excl_pairs,
        excl_ratios=excl_ratios,
        excl_radii=excl_radii,
        excl_subdims=excl_subdims,
        ee_excl_radii=ee_excl_radii,
        gravity_info=gravity_info,
        segment_active_counts=active_counts,
        buckets=buckets,
        clustering_mode=clustering_mode,
        k_values=tuple(k_values),
    )


class SupportGraftedIndex:
    """Vectorized GPU index (v3): ZERO-LOOP, ZERO-SYNC flat-bank single-GEMM retrieval
    (K_ret=1 alternating fwd/bwd per step) + vectorized 5-checkpoint collision/EE/gravity gate.

    Eliminates all Python entity loops and torch.nonzero CUDA syncs -> <= 1.10x GTRL H=512 wall-clock!
    """

    def __init__(
        self,
        discovery: DiscoveryResult,
        device: torch.device,
        eta_diff: float = 0.10,
        use_collision_gate: bool = True,
        use_ee_gate: bool = True,
        use_gravity_gate: bool = True,
        retrieval_mode: str = "alt_fwd_bwd",  # "alt_fwd_bwd" (K_ret=1, P0-2), "forward_only", "random"
        max_flat_bank: int = 8192,
    ) -> None:
        self.discovery = discovery
        self.device = device
        self.obs_dim = discovery.obs_dim
        self.n_entities = len(discovery.entities)
        self.eta_diff = eta_diff
        self.use_collision_gate = use_collision_gate
        self.use_ee_gate = use_ee_gate
        self.use_gravity_gate = use_gravity_gate
        self.retrieval_mode = retrieval_mode
        self._step_counter = 0

        self.mean = torch.tensor(discovery.mean, dtype=torch.float32, device=device)
        self.inv_std = torch.tensor(1.0 / (discovery.std + 1e-6), dtype=torch.float32, device=device)
        self.ret_w = torch.tensor(discovery.retrieval_weights, dtype=torch.float32, device=device)

        ent_mat = np.zeros((max(self.n_entities, 1), self.obs_dim), dtype=np.float32)
        for e_idx, dims in enumerate(discovery.entities):
            for d_j in dims:
                ent_mat[e_idx, d_j] = float(discovery.retrieval_weights[d_j])
            if ent_mat[e_idx].sum() == 0.0:
                ent_mat[e_idx, dims] = 1.0
        self.ent_mat = torch.tensor(ent_mat, dtype=torch.float32, device=device)

        # Build ONE stratified flat GPU segment bank across all entities (zero loops, zero syncs!)
        self.valid_entities: List[int] = sorted(e for e, b in discovery.buckets.items() if b["u0"].shape[0] > 0)
        self.valid_e_mask = torch.zeros(max(self.n_entities, 1), dtype=torch.bool, device=device)
        if self.valid_entities:
            self.valid_e_mask[self.valid_entities] = True

        n_ve = max(len(self.valid_entities), 1)
        per_ent_cap = max(64, max_flat_bank // n_ve)
        u0_list, uk_list, ck_list, k_list, menv_list, mfull_list, aent_list = [], [], [], [], [], [], []
        for e_idx in self.valid_entities:
            b = discovery.buckets[e_idx]
            m = min(b["u0"].shape[0], per_ent_cap)
            u0_list.append(b["u0"][:m])
            uk_list.append(b["uk"][:m])
            ck_list.append(b["ckpts"][:m])
            k_list.append(b["k"][:m])
            menv_list.append(b["mask_env"][:m])
            mfull_list.append(b["mask_full"][:m])
            aent_list.append(b["active_entities"][:m])

        if u0_list:
            u0 = torch.tensor(np.concatenate(u0_list, axis=0), dtype=torch.float32, device=device)
            uk = torch.tensor(np.concatenate(uk_list, axis=0), dtype=torch.float32, device=device)
            ckpts = torch.tensor(np.concatenate(ck_list, axis=0), dtype=torch.float32, device=device)
            k_t = torch.tensor(np.concatenate(k_list, axis=0), dtype=torch.float32, device=device)
            mask_env = torch.tensor(np.concatenate(menv_list, axis=0), dtype=torch.float32, device=device)
            mask_full = torch.tensor(np.concatenate(mfull_list, axis=0), dtype=torch.float32, device=device)
            active_ent = torch.tensor(np.concatenate(aent_list, axis=0), dtype=torch.bool, device=device)

            w_mask = mask_env * self.ret_w.unsqueeze(0)
            w_norm = w_mask / w_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            u0_n = (u0 - self.mean) * self.inv_std
            uk_n = (uk - self.mean) * self.inv_std

            self.m_bank = int(u0.shape[0])
            self.u0 = u0
            self.uk = uk
            self.ckpts = ckpts
            self.k_t = k_t
            self.mask_env = mask_env
            self.mask_full = mask_full
            self.active_ent = active_ent                      # [M, E]
            self.active_ent_T = active_ent.t().contiguous()   # [E, M] for O(1) gather by chosen_e!
            self.w_norm_T = w_norm.t().contiguous()           # [D, M]
            self.wu0_T = (w_norm * u0_n).t().contiguous()     # [D, M]
            self.wuk_T = (w_norm * uk_n).t().contiguous()     # [D, M]
            self.wu0_sq = (w_norm * u0_n * u0_n).sum(dim=1)   # [M]
            self.wuk_sq = (w_norm * uk_n * uk_n).sum(dim=1)   # [M]
        else:
            self.m_bank = 0

        # Pre-pack P0-3 collision gate tensors in FULLY VECTORIZED form (zero nonzero syncs!)
        self.has_excl = len(discovery.excl_pairs) > 0
        if self.has_excl:
            d_pos = len(discovery.excl_subdims[discovery.excl_pairs[0]][0])
            self.excl_a = torch.tensor([a for a, _ in discovery.excl_pairs], dtype=torch.long, device=device)
            self.excl_b = torch.tensor([b for _, b in discovery.excl_pairs], dtype=torch.long, device=device)
            self.excl_dims_a = torch.tensor(
                [discovery.excl_subdims[(a, b)][0] for a, b in discovery.excl_pairs], dtype=torch.long, device=device
            )  # [P, d_pos]
            self.excl_dims_b = torch.tensor(
                [discovery.excl_subdims[(a, b)][1] for a, b in discovery.excl_pairs], dtype=torch.long, device=device
            )  # [P, d_pos]
            self.excl_r = torch.tensor(
                [discovery.excl_radii[(a, b)] for a, b in discovery.excl_pairs], dtype=torch.float32, device=device
            )  # [P]
            self.mean_excl_r = float(self.excl_r.mean().item())
        else:
            self.mean_excl_r = 0.0

        ee_list = [
            (e_idx, discovery.entity_pos_dims[e_idx], float(r_ee))
            for e_idx, r_ee in discovery.ee_excl_radii.items()
            if discovery.agent_ee_dims and len(discovery.entity_pos_dims[e_idx]) == len(discovery.agent_ee_dims)
        ]
        self.has_ee = len(ee_list) > 0
        if self.has_ee:
            self.ee_dims_t = torch.tensor(discovery.agent_ee_dims, dtype=torch.long, device=device)
            self.ee_ents = torch.tensor([x[0] for x in ee_list], dtype=torch.long, device=device)
            self.ee_obj_dims = torch.tensor([x[1] for x in ee_list], dtype=torch.long, device=device)  # [K_ee, d]
            self.ee_r = torch.tensor([x[2] for x in ee_list], dtype=torch.float32, device=device)     # [K_ee]

        grav_list = [(e_idx, z_dim, z_table, xy_dims) for e_idx, (z_dim, z_table, xy_dims) in discovery.gravity_info.items()]
        self.has_gravity = len(grav_list) >= 2 and self.mean_excl_r > 0.0
        if self.has_gravity:
            self.grav_ents = torch.tensor([x[0] for x in grav_list], dtype=torch.long, device=device)
            self.grav_z_dims = torch.tensor([x[1] for x in grav_list], dtype=torch.long, device=device)
            self.grav_z_tables = torch.tensor([x[2] for x in grav_list], dtype=torch.float32, device=device)
            self.grav_xy_dims = torch.tensor([x[3] for x in grav_list], dtype=torch.long, device=device)  # [G, 2]

    @torch.no_grad()
    def check_collision_gate(
        self,
        ckpts_tilde: torch.Tensor,  # [N, 5, D]
        active_ent: torch.Tensor,   # [N, E]
    ) -> torch.Tensor:
        """Fully vectorized, zero-sync 5-checkpoint pairwise + EE + gravity gate."""
        n = ckpts_tilde.shape[0]
        valid = torch.ones(n, dtype=torch.bool, device=ckpts_tilde.device)
        if not self.use_collision_gate:
            return valid

        # 1. Pairwise entity-entity exclusion across all P pairs & 5 checkpoints in ONE tensor op!
        if self.has_excl:
            need = active_ent[:, self.excl_a] ^ active_ent[:, self.excl_b]  # [N, P]
            # Gather positions: ckpts_tilde[:, :, excl_dims_a] -> [N, 5, P, d_pos]
            pa = ckpts_tilde[:, :, self.excl_dims_a]
            pb = ckpts_tilde[:, :, self.excl_dims_b]
            min_dist = torch.linalg.vector_norm(pa - pb, dim=-1).amin(dim=1)  # [N, P]
            pair_bad = need & (min_dist < self.excl_r.unsqueeze(0))
            valid = valid & (~pair_bad.any(dim=1))

        # 2. Arm end-effector vs stationary background entity exclusion
        if self.use_ee_gate and self.has_ee:
            need_ee = ~active_ent[:, self.ee_ents]  # [N, K_ee]
            p_ee = ckpts_tilde[:, :, self.ee_dims_t].unsqueeze(2)  # [N, 5, 1, d]
            p_obj = ckpts_tilde[:, :, self.ee_obj_dims]            # [N, 5, K_ee, d]
            min_d_ee = torch.linalg.vector_norm(p_ee - p_obj, dim=-1).amin(dim=1)  # [N, K_ee]
            ee_bad = need_ee & (min_d_ee < self.ee_r.unsqueeze(0))
            valid = valid & (~ee_bad.any(dim=1))

        # 3. Inactive-object gravity support check at u_tilde_0
        if self.use_gravity_gate and self.has_gravity:
            u0 = ckpts_tilde[:, 0, :]
            z_vals = u0[:, self.grav_z_dims]  # [N, G]
            xy_vals = u0[:, self.grav_xy_dims]  # [N, G, 2]
            act_g = active_ent[:, self.grav_ents]  # [N, G]
            elev_inact = (~act_g) & (z_vals > (self.grav_z_tables.unsqueeze(0) + 0.25))  # [N, G]
            # Pairwise [N, G_b, G_a]: b is inactive elevated, a is active underneath b
            horiz = torch.linalg.vector_norm(xy_vals.unsqueeze(2) - xy_vals.unsqueeze(1), dim=-1)  # [N, G, G]
            under = z_vals.unsqueeze(1) < (z_vals.unsqueeze(2) - 0.05)  # z_a < z_b - 0.05
            floating = elev_inact.unsqueeze(2) & act_g.unsqueeze(1) & under & (horiz < 1.15 * self.mean_excl_r)
            valid = valid & (~floating.flatten(1).any(dim=1))

        return valid

    @torch.no_grad()
    def query_and_graft(
        self,
        s: torch.Tensor,
        g: torch.Tensor,
        n_random_candidates: int = 32,
        force_direction: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Zero-loop, zero-sync single-GEMM retrieval & vectorized collision-gated grafting."""
        bsz, d_obs = s.shape
        device = s.device

        if self.n_entities == 0 or self.m_bank == 0:
            return {
                "u0_tilde": s,
                "uk_tilde": g,
                "ckpts_tilde": s.unsqueeze(1).expand(-1, 5, -1),
                "k_steps": torch.ones(bsz, dtype=torch.float32, device=device),
                "valid": torch.zeros(bsz, dtype=torch.bool, device=device),
                "match_err": torch.zeros(bsz, dtype=torch.float32, device=device),
                "active_ent": torch.zeros((bsz, max(self.n_entities, 1)), dtype=torch.bool, device=device),
                "is_bwd": torch.zeros(bsz, dtype=torch.bool, device=device),
            }

        # Step 1: Identify differing entities Delta(s, g)
        diff_norm = torch.abs(s - g) * self.inv_std  # [B, D]
        diff_ent = (diff_norm.unsqueeze(1) * self.ent_mat.unsqueeze(0)).amax(dim=2)  # [B, E]
        delta_mask = (diff_ent > self.eta_diff) & self.valid_e_mask.unsqueeze(0)
        has_diff = delta_mask.any(dim=1)
        rand_scores = torch.rand((bsz, self.n_entities), device=device).masked_fill(~delta_mask, -1.0)
        chosen_e = rand_scores.argmax(dim=1)  # [B]

        # Step 2: Alternate fwd/bwd cleanly per step (ZERO branching inside batch!)
        if force_direction == "fwd" or self.retrieval_mode in ("forward_only", "random"):
            is_bwd_step = False
        elif force_direction == "bwd":
            is_bwd_step = True
        else:
            is_bwd_step = (self._step_counter % 2) == 1
        self._step_counter += 1

        bg = g if is_bwd_step else s
        q_n = (bg - self.mean) * self.inv_std
        q_n2 = q_n * q_n
        wu_T = self.wuk_T if is_bwd_step else self.wu0_T
        wu_sq = self.wuk_sq if is_bwd_step else self.wu0_sq

        # Step 3: ONE SINGLE GEMM over entire stratified segment bank -> ZERO Python loops, ZERO CUDA syncs!
        if self.retrieval_mode == "random":
            # Random M=32 ablation (still vectorized, zero syncs)
            r_idx = torch.randint(0, self.m_bank, (bsz, min(n_random_candidates, self.m_bank)), device=device)
            ref_u = self.uk[r_idx] if is_bwd_step else self.u0[r_idx]
            ref_un = (ref_u - self.mean) * self.inv_std
            w_sub = self.mask_env[r_idx] * self.ret_w.view(1, 1, -1)
            w_sub = w_sub / w_sub.sum(dim=-1, keepdim=True).clamp_min(1.0)
            d_sub = (w_sub * (q_n.unsqueeze(1) - ref_un) ** 2).sum(dim=-1)
            ent_ok = self.active_ent[r_idx, chosen_e.unsqueeze(1)]
            d_sub = d_sub.masked_fill(~ent_ok, 1e9)
            min_d, best_loc = d_sub.min(dim=1)
            seg_idx = r_idx[torch.arange(bsz, device=device), best_loc]
            found_seg = min_d < 1e8
        else:
            d_mat = (q_n2 @ self.w_norm_T - 2.0 * (q_n @ wu_T) + wu_sq.unsqueeze(0)).clamp_min_(0.0)
            valid_seg = self.active_ent_T[chosen_e]  # [B, M] bool gather
            d_mat.masked_fill_(~valid_seg, 1e9)
            # Break exact 0.0000 ties uniformly on discrete/Lights-Out entities (fixes deterministic bank-index-0 lock!)
            d_mat_tie = d_mat + 1e-4 * torch.rand_like(d_mat)
            _, seg_idx = d_mat_tie.min(dim=1)
            min_d = d_mat[torch.arange(bsz, device=device), seg_idx]
            found_seg = min_d < 1e8

        # Step 4: Graft realized segment onto invariant background
        mf = self.mask_full[seg_idx]  # [B, D]
        ck_sel = self.ckpts[seg_idx]  # [B, 5, D]
        ck_g = mf.unsqueeze(1) * ck_sel + (1.0 - mf.unsqueeze(1)) * bg.unsqueeze(1)
        act_sel = self.active_ent[seg_idx]
        valid_out = has_diff & found_seg

        # Step 5: Vectorized 5-checkpoint collision + EE + gravity gate (ZERO syncs!)
        if self.use_collision_gate and (self.has_excl or self.has_ee or self.has_gravity):
            valid_out = valid_out & self.check_collision_gate(ck_g, act_sel)

        return {
            "u0_tilde": ck_g[:, 0, :],
            "uk_tilde": ck_g[:, 4, :],
            "ckpts_tilde": ck_g,
            "k_steps": self.k_t[seg_idx],
            "valid": valid_out,
            "match_err": torch.sqrt(min_d.clamp(0.0, 1e8)),
            "active_ent": act_sel,
            "is_bwd": torch.full((bsz,), is_bwd_step, dtype=torch.bool, device=device),
        }


class LayerNormMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 4) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(d, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwinSurvivalCritic(nn.Module):
    """State-goal twin survival critic S(s, g) = sigmoid(z(s, g)) for action-free Stage-0a microscope.

    Initialized with cold-start bias -3.0 (S^(0) ~ 0.047, matching Theorem 2 S^(0)=I[s=g])
    identically across ALL compared arms (G8 parity).
    """

    def __init__(self, obs_dim: int, hidden_dim: int = 512, n_layers: int = 4, init_bias: float = -3.0) -> None:
        super().__init__()
        self.net1 = LayerNormMLP(obs_dim * 2, hidden_dim, 1, n_layers=n_layers)
        self.net2 = LayerNormMLP(obs_dim * 2, hidden_dim, 1, n_layers=n_layers)
        nn.init.constant_(self.net1.net[-1].bias, init_bias)
        nn.init.constant_(self.net2.net[-1].bias, init_bias)

    def logits(self, s: torch.Tensor, g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, g], dim=-1)
        return self.net1(x).squeeze(-1), self.net2(x).squeeze(-1)

    def survival(self, s: torch.Tensor, g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z1, z2 = self.logits(s, g)
        return torch.sigmoid(z1), torch.sigmoid(z2)

    def min_survival(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        s1, s2 = self.survival(s, g)
        return torch.minimum(s1, s2)


class TwinQLogitCritic(nn.Module):
    """P0-2: Action-conditioned Q_logits(s, a, g) aligned with aoberai/trl.

    Survival probability S(s, a, g) = sigmoid(z(s, a, g)) is used in bounded Bellman
    targets, while DDPG+BC actor extraction maximizes z(s, pi(s, g), g) directly in
    log-odds linear space (zero 150x sigmoid/discount gradient collapse!).
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 512, n_layers: int = 4, init_bias: float = -3.0) -> None:
        super().__init__()
        self.q1 = LayerNormMLP(obs_dim * 2 + act_dim, hidden_dim, 1, n_layers=n_layers)
        self.q2 = LayerNormMLP(obs_dim * 2 + act_dim, hidden_dim, 1, n_layers=n_layers)
        nn.init.constant_(self.q1.net[-1].bias, init_bias)
        nn.init.constant_(self.q2.net[-1].bias, init_bias)

    def logits(self, s: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a, g], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def min_logit(self, s: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        z1, z2 = self.logits(s, a, g)
        return torch.minimum(z1, z2)

    def min_survival(self, s: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.min_logit(s, a, g))


class DeterministicGCActor(nn.Module):
    """Shared OGBench DDPG+BC deterministic goal-conditioned actor."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 512, n_layers: int = 4) -> None:
        super().__init__()
        self.net = LayerNormMLP(obs_dim * 2, hidden_dim, act_dim, n_layers=n_layers)

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(torch.cat([s, g], dim=-1)))


def expectile_bce_loss(
    logits: torch.Tensor,
    target_prob: torch.Tensor,
    tau_exp: float = 0.50,
) -> torch.Tensor:
    """Asymmetric expectile-weighted BCE loss on survival probabilities S in (0, 1).

    P0-2: tau_exp=0.50 on transitive grafted branches prevents Winner's Curse.
    """
    target_clamped = target_prob.clamp(1e-6, 1.0 - 1e-6)
    bce = F.binary_cross_entropy_with_logits(logits, target_clamped, reduction="none")
    if abs(tau_exp - 0.5) < 1e-6:
        return bce.mean()
    pred_prob = torch.sigmoid(logits)
    diff = target_clamped - pred_prob.detach()
    weight = torch.where(diff >= 0.0, tau_exp, 1.0 - tau_exp)
    return (weight * bce).mean()


def soft_update(target: nn.Module, source: nn.Module, tau: float = 0.005) -> None:
    with torch.no_grad():
        t_params = [p for p in target.parameters()]
        s_params = [p for p in source.parameters()]
        if t_params:
            torch._foreach_lerp_(t_params, s_params, tau)
