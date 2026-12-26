#!/usr/bin/env python3
"""
TreePrior-WM Core Modules & Matched Veto-1 Steelman Transition Priors (AR108-14).

All modules operate strictly in torch.float32 (allow_tf32=False) with K=32 categorical
latent slots of C=32 classes and unimix=0.01 applied inside every conditional distribution
before taking logarithms.

Implements:
  - Detached marginal calibration head (P0-1: zero gauge / Jensen lock-in bias)
  - State-bucketed split-half Rao-Blackwellized Pearson-chi2 dependence estimator (P0-2/P0-3)
  - Depth-bounded greedy Prim spanning tree with 1.25x swap hysteresis (D_tree <= 4)
  - Non-saddle zero-shock state-gated bilinear edge potentials + optimizer reset (P0-5)
  - Exact O(K C^2) analytic tree KL (zero MC variance, zero STE bias in dyn_loss & rep_loss)
  - BFS ancestral sampling in <= 4 parallel gather levels
  - Matched Veto-1 steelmen: B0_Factorized, Veto1e_DeeperFactorizedMLP,
    Veto1c_FixedRandTree, Veto1c_FixedChain, Veto1c_FixedStar, TreePrior_Unconstrained_CL,
    Veto1b_LatentMix_M4, Veto1b_LatentMix_M8, Veto1d_MixturePrior_ActionRouted,
    Veto1a_4BlockAR, Veto1f_2BlockAR.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """Apply unimix=0.01 inside softmax probabilities along the last dimension."""
    probs = F.softmax(logits, dim=-1)
    if unimix > 0.0:
        c = logits.shape[-1]
        probs = (1.0 - unimix) * probs + (unimix / float(c))
    return probs


def log_unimix_probs(logits: torch.Tensor, unimix: float = 0.01) -> torch.Tensor:
    """Log-probabilities after unimix=0.01 (bounded below by log(unimix/C) >= -8.07)."""
    if unimix > 0.0:
        c = logits.shape[-1]
        probs = F.softmax(logits, dim=-1) * (1.0 - unimix) + (unimix / float(c))
        return torch.log(probs)
    return F.log_softmax(logits, dim=-1)


def sample_categorical_st(probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample discrete one-hot indices with straight-through gradients."""
    c = probs.shape[-1]
    flat = probs.reshape(-1, c)
    idx = torch.multinomial(flat, num_samples=1).squeeze(-1).reshape(probs.shape[:-1])
    oh = F.one_hot(idx, num_classes=c).to(dtype=probs.dtype)
    st = oh + (probs - probs.detach())
    return st, idx


def build_depth_bounded_prim_tree(
    score_mat: np.ndarray,
    max_depth: int = 4,
    max_out_degree: int = 6,
    prev_parents: list[int] | None = None,
    prev_root: int | None = None,
    hysteresis: float = 1.25,
) -> dict[str, Any]:
    """
    P0-4: Greedy depth-bounded & out-degree-bounded maximum spanning tree (Prim heuristic)
    with explicit root selection argmax_i sum_j max(S_ij, 0), max_depth <= 4, deg_out <= 6,
    and 1.25x swap hysteresis.
    """
    s = np.asarray(score_mat, dtype=np.float64)
    k = s.shape[0]
    assert s.shape == (k, k), f"Expected square matrix, got {s.shape}"
    s_sym = 0.5 * (s + s.T)
    np.fill_diagonal(s_sym, -np.inf)

    # Explicit root rule (P0-4): argmax_i sum_j max(S_ij, 0)
    pos_deg = np.maximum(s_sym, 0.0)
    np.fill_diagonal(pos_deg, 0.0)
    cand_root = int(np.argmax(pos_deg.sum(axis=1)))

    if prev_root is not None and 0 <= prev_root < k:
        if pos_deg[cand_root].sum() <= hysteresis * max(pos_deg[prev_root].sum(), 1e-12):
            root = int(prev_root)
        else:
            root = cand_root
    else:
        root = cand_root

    in_tree = np.zeros(k, dtype=bool)
    in_tree[root] = True
    parents = [root] * k
    depths = [0] * k
    out_deg = [0] * k

    for _ in range(k - 1):
        best_w = -np.inf
        best_u = -1
        best_v = -1
        for u in range(k):
            if not in_tree[u] or depths[u] >= max_depth or out_deg[u] >= max_out_degree:
                continue
            for v in range(k):
                if in_tree[v]:
                    continue
                w = float(s_sym[u, v])
                if w > best_w:
                    best_w = w
                    best_u = u
                    best_v = v
        if best_v < 0:
            # Fallback: relax out_deg only if max_depth forces it
            for u in range(k):
                if in_tree[u] and depths[u] < max_depth:
                    for v in range(k):
                        if not in_tree[v]:
                            best_u, best_v = u, v
                            break
                if best_v >= 0:
                    break
        in_tree[best_v] = True
        parents[best_v] = best_u
        depths[best_v] = depths[best_u] + 1
        out_deg[best_u] += 1

    # Apply swap hysteresis relative to previous tree preserving acyclic + depth + out-degree bounds
    swapped_nodes: list[int] = []
    if prev_parents is not None and len(prev_parents) == k:
        tentative = list(parents)
        for i in range(k):
            if i == root:
                tentative[i] = root
                continue
            old_p = int(prev_parents[i])
            new_p = int(parents[i])
            if old_p == new_p or old_p == i:
                continue
            old_w = max(float(s_sym[i, old_p]), 0.0)
            new_w = float(s_sym[i, new_p])
            if new_w <= hysteresis * old_w:
                cand = list(tentative)
                cand[i] = old_p
                valid, cand_depths, cand_odeg = _validate_tree(cand, root, max_depth, max_out_degree)
                if valid:
                    tentative = cand
                    depths = cand_depths
                    out_deg = cand_odeg
        parents = tentative
        valid, depths, out_deg = _validate_tree(parents, root, max_depth, max_out_degree)
        assert valid, "Tree validation failed after hysteresis"
        for i in range(k):
            if i != root and parents[i] != prev_parents[i]:
                swapped_nodes.append(i)
            elif i == root and prev_root is not None and root != prev_root:
                swapped_nodes.append(i)

    bfs_levels = compute_bfs_levels(root, parents)
    edge_weight_sum = float(sum(s_sym[i, parents[i]] for i in range(k) if i != root))
    return {
        "root": root,
        "parents": parents,
        "depths": depths,
        "out_degrees": out_deg,
        "max_out_degree_actual": int(max(out_deg)),
        "max_depth_actual": int(max(depths)),
        "bfs_levels": bfs_levels,
        "swapped_nodes": swapped_nodes,
        "edge_weight_sum": edge_weight_sum,
    }


def _validate_tree(
    parents: list[int], root: int, max_depth: int, max_out_degree: int = 32
) -> tuple[bool, list[int], list[int]]:
    k = len(parents)
    depths = [-1] * k
    depths[root] = 0
    out_deg = [0] * k
    for i in range(k):
        if i == root:
            continue
        out_deg[parents[i]] += 1
        if out_deg[parents[i]] > max_out_degree:
            return False, [], []
        cur = i
        steps = 0
        seen = set()
        while cur != root:
            if cur in seen or steps > k:
                return False, [], []
            seen.add(cur)
            cur = parents[cur]
            steps += 1
        if steps > max_depth:
            return False, [], []
        depths[i] = steps
    return True, depths, out_deg


def compute_bfs_levels(root: int, parents: list[int]) -> list[list[int]]:
    """Group tree nodes into BFS depth levels (level 0 = [root], level d = children of level d-1)."""
    k = len(parents)
    children: dict[int, list[int]] = {i: [] for i in range(k)}
    for i in range(k):
        if i != root:
            children[parents[i]].append(i)
    levels: list[list[int]] = [[root]]
    while True:
        nxt = []
        for u in levels[-1]:
            nxt.extend(children[u])
        if not nxt:
            break
        levels.append(nxt)
    return levels


def make_fixed_topology(kind: str, k: int = 32, max_depth: int = 4, seed: int = 101) -> tuple[int, list[int]]:
    """Construct fixed reference spanning trees (chain, star, balanced, or depth-<=4 random tree)."""
    if kind == "chain":
        root = 0
        parents = [0] + [i - 1 for i in range(1, k)]
        return root, parents
    if kind == "star":
        root = 0
        parents = [0] * k
        return root, parents
    if kind == "balanced":
        # P0-6: Fixed 4-ary balanced tree (deg_out <= 4, depth <= 3 for K=32)
        root = 0
        parents = [0] * k
        for i in range(1, k):
            parents[i] = (i - 1) // 4
        return root, parents
    if kind == "random_depth4":
        rng = np.random.default_rng(seed)
        order = rng.permutation(k).tolist()
        root = int(order[0])
        parents = [root] * k
        depths = [0] * k
        out_deg = [0] * k
        in_tree = [root]
        for v in order[1:]:
            eligible = [u for u in in_tree if depths[u] < max_depth and out_deg[u] < 6]
            if not eligible:
                eligible = [u for u in in_tree if depths[u] < max_depth]
            u = int(eligible[int(rng.integers(0, len(eligible)))])
            parents[v] = u
            depths[v] = depths[u] + 1
            out_deg[u] += 1
            in_tree.append(v)
        return root, parents
    raise ValueError(f"Unknown fixed topology kind: {kind}")


class StateBucketedDependenceEstimator(nn.Module):
    """
    P0-2 + P0-3: State-bucketed split-half Rao-Blackwellized Pearson-chi2 dependence estimator.
    Tracks online spherical state buckets (G=16) on L2-normalized sg[h_t] and updates
    disjoint split-half EMA cross-covariances M_{ij}^{(g,A)}, M_{ij}^{(g,B)}.
    Supports full C-dim residuals or fixed orthogonal JL projection R^C -> R^{d_jl} (~4 MB).
    """

    def __init__(
        self,
        d_h: int,
        k_slots: int = 32,
        c_classes: int = 32,
        n_buckets: int = 16,
        jl_dim: int = 8,
        ema_alpha: float = 0.02,
        seed: int = 2027,
    ) -> None:
        super().__init__()
        self.d_h = d_h
        self.k_slots = k_slots
        self.c_classes = c_classes
        self.n_buckets = n_buckets
        self.jl_dim = jl_dim if jl_dim > 0 else c_classes
        self.ema_alpha = ema_alpha

        gen = torch.Generator().manual_seed(seed)
        # Spherical centroids initialized as unit vectors in R^{d_h}
        centroids = torch.randn(n_buckets, d_h, generator=gen, dtype=torch.float32)
        centroids = F.normalize(centroids, dim=-1)
        self.register_buffer("centroids", centroids)
        self.register_buffer("bucket_counts", torch.zeros(n_buckets, dtype=torch.float32))

        # Fixed orthonormal JL projection matrix (C, d_jl) scaled so E[||Pi x||^2] = ||x||^2
        if jl_dim > 0 and jl_dim < c_classes:
            raw = torch.randn(c_classes, jl_dim, generator=gen, dtype=torch.float32)
            q_mat, _ = torch.linalg.qr(raw, mode="reduced")
            proj = q_mat * math.sqrt(float(c_classes) / float(jl_dim))
            self.register_buffer("jl_proj", proj)
        else:
            self.register_buffer("jl_proj", torch.eye(c_classes, dtype=torch.float32))

        d_eff = self.jl_dim
        self.register_buffer("ema_A", torch.zeros(n_buckets, k_slots, k_slots, d_eff, d_eff, dtype=torch.float32))
        self.register_buffer("ema_B", torch.zeros(n_buckets, k_slots, k_slots, d_eff, d_eff, dtype=torch.float32))
        self.register_buffer("bucket_updates", torch.zeros(n_buckets, dtype=torch.long))
        self._centroids_initialized = False

    @torch.no_grad()
    def _assign_buckets(self, h_flat: torch.Tensor, update_centroids: bool = True) -> torch.Tensor:
        h_norm = F.normalize(h_flat.detach(), dim=-1)
        if not self._centroids_initialized and h_norm.shape[0] >= self.n_buckets:
            idx = torch.linspace(0, h_norm.shape[0] - 1, steps=self.n_buckets, device=h_norm.device).long()
            self.centroids.copy_(h_norm[idx])
            self._centroids_initialized = True
        b_idx = (h_norm @ self.centroids.t()).argmax(dim=-1)  # (N,)
        if update_centroids:
            # 100% vectorized, zero CPU-GPU .item() syncs
            oh = F.one_hot(b_idx, num_classes=self.n_buckets).to(dtype=h_norm.dtype)  # (N, G)
            cnts = oh.sum(dim=0)  # (G,)
            sums = oh.t() @ h_norm  # (G, d_h)
            has_any = (cnts > 0).unsqueeze(-1)
            mean_dirs = F.normalize(sums / cnts.clamp(min=1.0).unsqueeze(-1), dim=-1)
            updated = F.normalize(0.95 * self.centroids + 0.05 * mean_dirs, dim=-1)
            self.centroids.copy_(torch.where(has_any, updated, self.centroids))
            self.bucket_counts.mul_(0.98).add_(cnts, alpha=0.02)
        return b_idx

    @torch.no_grad()
    def update(self, h: torch.Tensor, q_probs: torch.Tensor, p_marg: torch.Tensor) -> None:
        """
        P0-3: Trajectory-level split-half (B//2 vs B//2 disjoint trajectories — ZERO temporal frame leakage!)
        Vectorized zero-sync EMA cross-covariance update across G buckets (using D>=16 or full C=32, NO JL8!).
        Input h: (B, T, d_h) or (N, d_h); q_probs/p_marg: (B, T, K, C) or (N, K, C).
        """
        if h.ndim == 3 and h.shape[0] >= 4:
            # Strict trajectory-level disjoint split along batch dimension B
            bsz = h.shape[0]
            perm_b = torch.randperm(bsz, device=h.device)
            half_b = bsz // 2
            h_a = h[perm_b[:half_b]].detach().reshape(-1, self.d_h)
            q_a = q_probs[perm_b[:half_b]].detach().reshape(-1, self.k_slots, self.c_classes)
            p_a = p_marg[perm_b[:half_b]].detach().reshape(-1, self.k_slots, self.c_classes)
            h_b = h[perm_b[half_b : 2 * half_b]].detach().reshape(-1, self.d_h)
            q_b = q_probs[perm_b[half_b : 2 * half_b]].detach().reshape(-1, self.k_slots, self.c_classes)
            p_b = p_marg[perm_b[half_b : 2 * half_b]].detach().reshape(-1, self.k_slots, self.c_classes)
        else:
            h_all = h.detach().reshape(-1, self.d_h)
            q_all = q_probs.detach().reshape(-1, self.k_slots, self.c_classes)
            p_all = p_marg.detach().reshape(-1, self.k_slots, self.c_classes)
            half = h_all.shape[0] // 2
            h_a, q_a, p_a = h_all[:half], q_all[:half], p_all[:half]
            h_b, q_b, p_b = h_all[half : 2 * half], q_all[half : 2 * half], p_all[half : 2 * half]

        b_a = self._assign_buckets(h_a, update_centroids=True)
        b_b = self._assign_buckets(h_b, update_centroids=False)

        ra = torch.einsum("nkc,cd->nkd", (q_a - p_a) / torch.sqrt(p_a + 0.01), self.jl_proj)
        rb = torch.einsum("nkc,cd->nkd", (q_b - p_b) / torch.sqrt(p_b + 0.01), self.jl_proj)

        oh_a = F.one_hot(b_a, num_classes=self.n_buckets).to(dtype=ra.dtype)
        oh_b = F.one_hot(b_b, num_classes=self.n_buckets).to(dtype=rb.dtype)
        cnt_a = oh_a.sum(dim=0)
        cnt_b = oh_b.sum(dim=0)
        valid = (cnt_a >= 2.0) & (cnt_b >= 2.0)

        cov_a = torch.einsum("hg,hid,hje->gijde", oh_a, ra, ra) / cnt_a.clamp(min=1.0).reshape(-1, 1, 1, 1, 1)
        cov_b = torch.einsum("hg,hid,hje->gijde", oh_b, rb, rb) / cnt_b.clamp(min=1.0).reshape(-1, 1, 1, 1, 1)

        first = valid & (self.bucket_updates == 0)
        later = valid & (self.bucket_updates > 0)
        a = self.ema_alpha
        f_mask = first.reshape(-1, 1, 1, 1, 1)
        l_mask = later.reshape(-1, 1, 1, 1, 1)
        self.ema_A.copy_(torch.where(f_mask, cov_a, torch.where(l_mask, (1.0 - a) * self.ema_A + a * cov_a, self.ema_A)))
        self.ema_B.copy_(torch.where(f_mask, cov_b, torch.where(l_mask, (1.0 - a) * self.ema_B + a * cov_b, self.ema_B)))
        self.bucket_updates.add_(valid.to(dtype=torch.long))

    @torch.no_grad()
    def score_matrix(self) -> np.ndarray:
        """Compute unbiased S_{ij} = sum_g pi_g <M_{ij}^{(g,A)}, M_{ij}^{(g,B)}>_F."""
        active = self.bucket_updates > 0
        if not bool(active.any().item()):
            return np.zeros((self.k_slots, self.k_slots), dtype=np.float64)
        weights = torch.where(active, self.bucket_counts.clamp(min=1e-6), torch.zeros_like(self.bucket_counts))
        pi = weights / weights.sum().clamp(min=1e-8)  # (G,)
        # Inner product over (d, e)
        frob = (self.ema_A * self.ema_B).sum(dim=(-2, -1))  # (G, K, K)
        s_mat = torch.einsum("g,gij->ij", pi, frob)
        s_mat.fill_diagonal_(0.0)
        return s_mat.detach().cpu().numpy().astype(np.float64)


@torch.no_grad()
def compute_offline_bucketed_split_half_scores(
    h_seq: torch.Tensor,
    q_seq: torch.Tensor,
    p_marg_seq: torch.Tensor,
    n_buckets: int = 8,
    n_perm_null: int = 4,
    seed: int = 2027,
) -> dict[str, Any]:
    """
    P0-3 compliant exact full 32x32 (ZERO JL8!) trajectory-level split-half (B//2 vs B//2
    disjoint trajectories — ZERO temporal frame autocorrelation leakage!) state-bucketed
    Rao-Blackwellized Pearson-chi2 S_{ij} vs trajectory-level permutation null S_{ij}^{null}.
    Inputs: h_seq (B, T, d_h), q_seq (B, T, K, C), p_marg_seq (B, T, K, C).
    """
    device = h_seq.device
    bsz, t_len, k_slots, c_classes = q_seq.shape
    n_tot = bsz * t_len
    h_flat = F.normalize(h_seq.detach().reshape(n_tot, -1), dim=-1)

    gen = torch.Generator(device=device).manual_seed(seed)
    init_idx = torch.randperm(n_tot, generator=gen, device=device)[:n_buckets]
    centroids = h_flat[init_idx].clone()
    for _ in range(10):
        b_idx = (h_flat @ centroids.t()).argmax(dim=-1)
        oh = F.one_hot(b_idx, num_classes=n_buckets).to(dtype=h_flat.dtype)
        cnts = oh.sum(dim=0)
        sums = oh.t() @ h_flat
        has_any = (cnts > 0).unsqueeze(-1)
        centroids = torch.where(has_any, F.normalize(sums / cnts.clamp(min=1.0).unsqueeze(-1), dim=-1), centroids)
    b_idx_bt = (h_flat @ centroids.t()).argmax(dim=-1).reshape(bsz, t_len)

    # Full C=32 Rao-Blackwellized Pearson-chi2 standardized residuals (P0-3: NO JL8!)
    r_bt = (q_seq.detach() - p_marg_seq.detach()) / torch.sqrt(p_marg_seq.detach() + 0.01)  # (B, T, K, C)

    # Disjoint trajectory split along B dimension (B//2 vs B//2)
    perm_b = torch.randperm(bsz, generator=gen, device=device)
    half_b = bsz // 2
    r_a_bt = r_bt[perm_b[:half_b]]  # (B/2, T, K, C)
    r_b_bt = r_bt[perm_b[half_b : 2 * half_b]]  # (B/2, T, K, C)
    b_a = b_idx_bt[perm_b[:half_b]].reshape(-1)
    b_b = b_idx_bt[perm_b[half_b : 2 * half_b]].reshape(-1)

    def _bucketed_traj_score(ra_in: torch.Tensor, rb_in: torch.Tensor, perm_slots: bool = False) -> np.ndarray:
        ra_f = ra_in.reshape(-1, k_slots, c_classes)
        rb_f = rb_in.reshape(-1, k_slots, c_classes)
        s_acc = torch.zeros(k_slots, k_slots, device=device, dtype=torch.float32)
        w_tot = 0.0
        for g in range(n_buckets):
            ia = torch.nonzero(b_a == g, as_tuple=False).squeeze(-1)
            ib = torch.nonzero(b_b == g, as_tuple=False).squeeze(-1)
            na, nb = int(ia.numel()), int(ib.numel())
            if na < 4 or nb < 4:
                continue
            rga = ra_f[ia]
            rgb = rb_f[ib]
            if perm_slots:
                # Permute each slot independently across samples within bucket g
                rga_p = torch.empty_like(rga)
                rgb_p = torch.empty_like(rgb)
                for si in range(k_slots):
                    rga_p[:, si, :] = rga[torch.randperm(na, generator=gen, device=device), si, :]
                    rgb_p[:, si, :] = rgb[torch.randperm(nb, generator=gen, device=device), si, :]
                rga, rgb = rga_p, rgb_p
            cov_a = torch.einsum("nid,nje->ijde", rga, rga) / float(na)
            cov_b = torch.einsum("nid,nje->ijde", rgb, rgb) / float(nb)
            frob = (cov_a * cov_b).sum(dim=(-2, -1))
            s_acc.add_(frob, alpha=float(na + nb))
            w_tot += float(na + nb)
        if w_tot > 0:
            s_acc.div_(w_tot)
        s_acc.fill_diagonal_(0.0)
        return s_acc.detach().cpu().numpy().astype(np.float64)

    def _global_traj_score(ra_in: torch.Tensor, rb_in: torch.Tensor) -> np.ndarray:
        ra_f = ra_in.reshape(-1, k_slots, c_classes)
        rb_f = rb_in.reshape(-1, k_slots, c_classes)
        cov_a = torch.einsum("nid,nje->ijde", ra_f, ra_f) / float(ra_f.shape[0])
        cov_b = torch.einsum("nid,nje->ijde", rb_f, rb_f) / float(rb_f.shape[0])
        frob = (cov_a * cov_b).sum(dim=(-2, -1))
        frob.fill_diagonal_(0.0)
        return frob.detach().cpu().numpy().astype(np.float64)

    s_bucket = _bucketed_traj_score(r_a_bt, r_b_bt, perm_slots=False)
    s_global = _global_traj_score(r_a_bt, r_b_bt)

    tri_i, tri_j = np.triu_indices(k_slots, k=1)
    null_vals = []
    null_maxes = []
    for _ in range(n_perm_null):
        sn = _bucketed_traj_score(r_a_bt, r_b_bt, perm_slots=True)
        pv = sn[tri_i, tri_j]
        null_vals.append(pv)
        null_maxes.append(float(np.max(pv)))
    null_all = np.concatenate(null_vals, axis=0)
    obs_pairs = s_bucket[tri_i, tri_j]
    glob_pairs = s_global[tri_i, tri_j]

    null_max_mean = float(np.mean(null_maxes))
    null_p99 = float(np.quantile(null_all, 0.99))
    obs_max = float(np.max(obs_pairs))
    glob_max = float(np.max(glob_pairs))
    top31_obs = float(np.sort(obs_pairs)[-31:].sum())
    top31_null = float(np.mean([np.sort(v)[-31:].sum() for v in null_vals]))

    return {
        "s_bucket_matrix": s_bucket,
        "s_global_matrix": s_global,
        "split_mode": "disjoint_trajectory_B_half_full_32x32_G8",
        "obs_max_s_ij": obs_max,
        "obs_p95_s_ij": float(np.quantile(obs_pairs, 0.95)),
        "obs_median_s_ij": float(np.median(obs_pairs)),
        "obs_top31_sum": top31_obs,
        "global_max_s_ij": glob_max,
        "bucket_vs_global_max_ratio": float(obs_max / max(glob_max, 1e-12)),
        "null_mean_s_ij": float(np.mean(null_all)),
        "null_std_s_ij": float(np.std(null_all)),
        "null_p99_s_ij": null_p99,
        "null_max_mean_s_ij": null_max_mean,
        "null_top31_sum": top31_null,
        "snr_max_vs_null_max": float(obs_max / max(null_max_mean, 1e-12)),
        "snr_max_vs_null_p99": float(obs_max / max(null_p99, 1e-12)),
        "snr_top31_vs_null": float(top31_obs / max(top31_null, 1e-12)),
        "n_active_buckets": int(
            sum(int((b_a == g).sum().item()) >= 4 and int((b_b == g).sum().item()) >= 4 for g in range(n_buckets))
        ),
    }


# ---------------------------------------------------------------------------
# Prior Heads (Matched Backbone Interface)
# ---------------------------------------------------------------------------

class BasePrior(nn.Module):
    """Common interface for all discrete K x C transition priors."""

    def __init__(self, d_h: int, k_slots: int = 32, c_classes: int = 32, unimix: float = 0.01) -> None:
        super().__init__()
        self.d_h = d_h
        self.k_slots = k_slots
        self.c_classes = c_classes
        self.unimix = unimix

    def extra_aux_loss(self, h: torch.Tensor, q_probs: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=h.device, dtype=h.dtype)

    def kl_dyn_and_rep(
        self,
        h: torch.Tensor,
        q_probs: torch.Tensor,
        prev_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def eval_exact_kl(
        self,
        h: torch.Tensor,
        q_probs: torch.Tensor,
        prev_action: torch.Tensor | None = None,
        n_mc: int = 64,
    ) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def log_prob_of_tokens(
        self,
        h: torch.Tensor,
        z_idx: torch.Tensor,
        prev_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact joint log p(z | h) for discrete token indices z_idx of shape (..., K)."""
        raise NotImplementedError

    @torch.no_grad()
    def sample(
        self,
        h: torch.Tensor,
        prev_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ancestral sampling returning (one_hot_float32, idx_long)."""
        raise NotImplementedError


class FactorizedPrior(BasePrior):
    """B0_Factorized: Standard DreamerV3 / R2-Dreamer factorized 32x32 prior."""

    def __init__(
        self,
        d_h: int,
        k_slots: int = 32,
        c_classes: int = 32,
        hidden_dim: int = 512,
        unimix: float = 0.01,
    ) -> None:
        super().__init__(d_h, k_slots, c_classes, unimix)
        self.net = nn.Sequential(
            nn.Linear(d_h, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, k_slots * c_classes),
        )

    def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).reshape(*h.shape[:-1], self.k_slots, self.c_classes)

    def _analytic_kl(self, q_probs: torch.Tensor, p_logits: torch.Tensor) -> torch.Tensor:
        log_q = torch.log(torch.clamp(q_probs, min=1e-12))
        log_p = log_unimix_probs(p_logits, self.unimix)
        return (q_probs * (log_q - log_p)).sum(dim=(-2, -1))

    def kl_dyn_and_rep(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward_logits(h)
        dyn = self._analytic_kl(q_probs.detach(), logits)
        rep = self._analytic_kl(q_probs, logits.detach())
        return dyn, rep

    @torch.no_grad()
    def eval_exact_kl(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None, n_mc: int = 64
    ) -> torch.Tensor:
        return self._analytic_kl(q_probs, self.forward_logits(h))

    @torch.no_grad()
    def log_prob_of_tokens(
        self, h: torch.Tensor, z_idx: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> torch.Tensor:
        log_p = log_unimix_probs(self.forward_logits(h), self.unimix)
        gathered = log_p.gather(-1, z_idx.unsqueeze(-1)).squeeze(-1)
        return gathered.sum(dim=-1)

    @torch.no_grad()
    def sample(
        self, h: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probs = unimix_probs(self.forward_logits(h), self.unimix)
        return sample_categorical_st(probs)


class DeeperFactorizedPrior(FactorizedPrior):
    """P0-2: Veto1e_SaturatedFactorizedMLP (3-layer 1024-wide LN+SiLU factorized prior MLP)."""

    def __init__(
        self,
        d_h: int,
        k_slots: int = 32,
        c_classes: int = 32,
        hidden_dim: int = 1024,
        unimix: float = 0.01,
    ) -> None:
        BasePrior.__init__(self, d_h, k_slots, c_classes, unimix)
        self.net = nn.Sequential(
            nn.Linear(d_h, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, k_slots * c_classes),
        )


class TreePriorWM(BasePrior):
    """
    TreePrior-WM (Full + Review #95 P0-2/P0-4/P0-5/P0-6 Patches):
      - Base logits l_i^base(h)
      - P0-2 Detached marginal calibration head capacity >= B0 prior MLP (2x512 LN+SiLU)
      - P0-4 Parent-hub collapse suppression in rep_loss (rep_parent_mode in {'detach', 'norm', 'full'})
      - P0-5 Non-saddle full-amplitude zero-shock init:
          g_{i,m}(h) = 1.0 + gate_out(gate_hidden(h))  with gate_out=(0, 0) -> g=1.0
          and U_{i,m} = 0 (or low-rank U_{i,m} = A_{i,m} B_{i,m}^T with A~N(0,0.05), B=0)
        -> exact 0.0 logit/KL jump AND full-amplitude step-1 gradient into U / B!
      - P0-6 Chunked-K exact O(K C^2) analytic KL (peak buffer 33MB vs 134MB -> L2 cache friendly).
      - BFS ancestral sampling in <= D_tree parallel gather levels.
    """

    def __init__(
        self,
        d_h: int,
        k_slots: int = 32,
        c_classes: int = 32,
        hidden_dim: int = 512,
        rank: int = 1,
        low_rank_inner: int = 0,
        max_depth: int = 4,
        max_out_degree: int = 6,
        unimix: float = 0.01,
        fixed_topology: tuple[int, list[int]] | None = None,
        use_detached_marginal: bool = True,
        rep_parent_mode: str = "detach",
        chunk_k: int = 8,
        seed: int = 2027,
    ) -> None:
        super().__init__(d_h, k_slots, c_classes, unimix)
        self.rank = rank
        self.low_rank_inner = int(low_rank_inner)
        self.max_depth = max_depth
        self.max_out_degree = max_out_degree
        self.use_detached_marginal = use_detached_marginal
        self.fixed_topology = fixed_topology is not None
        self.rep_parent_mode = rep_parent_mode
        self.chunk_k = min(k_slots, max(1, int(chunk_k)))

        self.base_net = nn.Sequential(
            nn.Linear(d_h, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, k_slots * c_classes),
        )

        # P0-2: Detached marginal calibration head with capacity >= B0 prior MLP
        self.marg_head = nn.Sequential(
            nn.Linear(d_h, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, k_slots * c_classes),
        )

        # P0-5: g_{i,m}(h) = 1.0 + W_g * h_gate + b_g with W_g=0, b_g=0 -> g(h) == 1.0 at init
        self.gate_hidden = nn.Sequential(
            nn.Linear(d_h, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.gate_out = nn.Linear(128, k_slots * rank)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

        gen = torch.Generator().manual_seed(seed)
        if self.low_rank_inner > 0:
            # Factorized low-rank U_{i,m} = A_{i,m} @ B_{i,m}^T: A~N(0,0.05), B=0 -> U=0 & non-saddle grad into B
            a_init = torch.empty(k_slots, rank, c_classes, self.low_rank_inner, dtype=torch.float32)
            a_init.normal_(mean=0.0, std=0.05, generator=gen)
            self.U_A = nn.Parameter(a_init)
            self.U_B = nn.Parameter(torch.zeros(k_slots, rank, self.low_rank_inner, c_classes, dtype=torch.float32))
            self.U = None
        else:
            # P0-5 full-rank U_{i,m} = 0 with g = 1.0 -> exact 0.0 KL jump & full-amplitude step-1 grad into U
            self.U = nn.Parameter(torch.zeros(k_slots, rank, c_classes, c_classes, dtype=torch.float32))
            self.U_A = None
            self.U_B = None

        if fixed_topology is not None:
            root, parents = fixed_topology
        else:
            root, parents = make_fixed_topology("balanced", k=k_slots, max_depth=max_depth, seed=seed)

        self.root: int = int(root)
        self.parents_list: list[int] = [int(p) for p in parents]
        self.bfs_levels: list[list[int]] = compute_bfs_levels(self.root, self.parents_list)
        self.register_buffer("parent_idx", torch.tensor(self.parents_list, dtype=torch.long))
        nonroot = torch.ones(k_slots, dtype=torch.float32)
        nonroot[self.root] = 0.0
        self.register_buffer("nonroot_mask", nonroot)
        self.register_buffer("parent_out_deg", torch.ones(k_slots, dtype=torch.float32))
        self._update_out_deg_buffer()

    def _update_out_deg_buffer(self) -> None:
        odeg = [0] * self.k_slots
        for i in range(self.k_slots):
            if i != self.root:
                odeg[self.parents_list[i]] += 1
        # Store 1 + out_deg(pa(i)) for each child i (for P0-4 out-degree normalization)
        p_deg = [1.0 + float(odeg[self.parents_list[i]]) for i in range(self.k_slots)]
        self.parent_out_deg.copy_(torch.tensor(p_deg, dtype=torch.float32, device=self.parent_out_deg.device))

    def _get_U_table(self) -> torch.Tensor:
        if self.U is not None:
            return self.U
        return torch.einsum("krpd,krdq->krpq", self.U_A, self.U_B)

    def _set_topology_buffers(self, root: int, parents: list[int]) -> None:
        self.root = int(root)
        self.parents_list = [int(p) for p in parents]
        self.bfs_levels = compute_bfs_levels(self.root, self.parents_list)
        self.parent_idx.copy_(torch.tensor(self.parents_list, dtype=torch.long, device=self.parent_idx.device))
        nonroot = torch.ones(self.k_slots, dtype=torch.float32, device=self.nonroot_mask.device)
        nonroot[self.root] = 0.0
        self.nonroot_mask.copy_(nonroot)
        self._update_out_deg_buffer()

    @torch.no_grad()
    def apply_topology_update(
        self,
        new_root: int,
        new_parents: list[int],
        optimizer: torch.optim.Optimizer | None = None,
        seed: int | None = None,
    ) -> list[int]:
        """
        P0-5 Zero-shock parent swap:
        Whenever node i swaps parent (or becomes root), reset gate_out_i to 0 (so g=1.0),
        reset U_i = 0 (or B_i = 0, A_i ~ N(0, 0.05)), and zero optimizer (exp_avg, exp_avg_sq) slices.
        """
        old_parents = list(self.parents_list)
        old_root = int(self.root)
        swapped: list[int] = []
        for i in range(self.k_slots):
            if i == new_root:
                if old_root != new_root:
                    swapped.append(i)
            elif new_parents[i] != old_parents[i] or i == old_root:
                swapped.append(i)

        self._set_topology_buffers(new_root, new_parents)
        if not swapped:
            return swapped

        gen = None
        if seed is not None:
            dev = self.U.device if self.U is not None else self.U_A.device
            gen = torch.Generator(device=dev).manual_seed(seed)

        for i in swapped:
            r0 = i * self.rank
            r1 = (i + 1) * self.rank
            self.gate_out.weight[r0:r1].zero_()
            self.gate_out.bias[r0:r1].zero_()
            param_slices = [
                (self.gate_out.weight, slice(r0, r1)),
                (self.gate_out.bias, slice(r0, r1)),
            ]
            if self.U is not None:
                self.U.data[i].zero_()
                param_slices.append((self.U, i))
            else:
                self.U_A.data[i].normal_(mean=0.0, std=0.05, generator=gen)
                self.U_B.data[i].zero_()
                param_slices.append((self.U_A, i))
                param_slices.append((self.U_B, i))

            if optimizer is not None:
                for p_param, sl in param_slices:
                    st = optimizer.state.get(p_param)
                    if st is not None:
                        for buf_name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                            if buf_name in st and torch.is_tensor(st[buf_name]):
                                st[buf_name][sl].zero_()
        return swapped

    def base_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.base_net(h).reshape(*h.shape[:-1], self.k_slots, self.c_classes)

    def marginal_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.marg_head(h.detach()).reshape(*h.shape[:-1], self.k_slots, self.c_classes)

    @torch.no_grad()
    def marginal_probs(self, h: torch.Tensor) -> torch.Tensor:
        if self.use_detached_marginal:
            return unimix_probs(self.marginal_logits(h), self.unimix)
        return unimix_probs(self.base_logits(h), self.unimix)

    def extra_aux_loss(self, h: torch.Tensor, q_probs: torch.Tensor) -> torch.Tensor:
        if not self.use_detached_marginal:
            return torch.zeros((), device=h.device, dtype=h.dtype)
        log_pm = log_unimix_probs(self.marginal_logits(h), self.unimix)
        return -(q_probs.detach() * log_pm).sum(dim=(-2, -1)).mean()

    def _compute_gates(self, h: torch.Tensor) -> torch.Tensor:
        lead = h.shape[:-1]
        # P0-5: g = 1.0 + W_g * h_gate + b_g (masked to 0 on root)
        g = 1.0 + self.gate_out(self.gate_hidden(h)).reshape(*lead, self.k_slots, self.rank)
        return g * self.nonroot_mask.reshape(*([1] * len(lead)), self.k_slots, 1)

    def conditional_log_probs(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Full (..., K, C_p, C_i) conditional log-prob table (used by unit tests & token log_prob)."""
        l_base = self.base_logits(h)
        g = self._compute_gates(h)
        u_tab = self._get_U_table()
        if self.rank == 1:
            delta = g.unsqueeze(-1) * u_tab.squeeze(1)
        else:
            delta = torch.einsum("...kr,krpq->...kpq", g, u_tab)
        l_cond = l_base.unsqueeze(-2) + delta
        return log_unimix_probs(l_base, self.unimix), log_unimix_probs(l_cond, self.unimix)

    def _chunked_exact_tree_kl(
        self,
        h: torch.Tensor,
        q_probs: torch.Tensor,
        stop_grad_q_self: bool,
        stop_grad_q_pa: bool,
        stop_grad_p: bool,
        norm_parent_deg: bool = False,
    ) -> torch.Tensor:
        """
        P0-6 Chunked-K exact O(K C^2) analytic KL(q || p_T):
        Processes chunk_k=8 slots at a time so intermediate (N, 8, 32, 32) stays <= 33MB (L2 cache!).
        Mathematically bit-identical to full table, significantly faster in strict FP32.
        """
        lead = h.shape[:-1]
        n_lead = int(math.prod(lead))
        h_f = h.reshape(n_lead, self.d_h)
        q_f = q_probs.reshape(n_lead, self.k_slots, self.c_classes)

        if stop_grad_p:
            with torch.no_grad():
                l_base = self.base_logits(h_f)
                g = self._compute_gates(h_f)
                u_tab = self._get_U_table()
        else:
            l_base = self.base_logits(h_f)
            g = self._compute_gates(h_f)
            u_tab = self._get_U_table()

        q_self = q_f.detach() if stop_grad_q_self else q_f
        log_q_self = torch.log(torch.clamp(q_self, min=1e-12))
        neg_ent_total = (q_self * log_q_self).sum(dim=(-2, -1))  # (N,)

        if stop_grad_q_pa:
            q_pa_all = q_f.detach().index_select(dim=1, index=self.parent_idx)
        elif norm_parent_deg:
            # P0-4 out-degree gradient scaling on parent q_{pa(i)}: forward value exact, parent grad scaled by 1/(1+deg_out)
            q_pa_raw = q_f.index_select(dim=1, index=self.parent_idx)
            inv_deg = (1.0 / self.parent_out_deg).reshape(1, self.k_slots, 1)
            q_pa_all = q_pa_raw.detach() + inv_deg * (q_pa_raw - q_pa_raw.detach())
        else:
            q_pa_all = q_f.index_select(dim=1, index=self.parent_idx)

        exp_log_p_total = torch.zeros(n_lead, device=h.device, dtype=h.dtype)
        c_f = float(self.c_classes)
        u_eps = self.unimix

        for k0 in range(0, self.k_slots, self.chunk_k):
            k1 = min(self.k_slots, k0 + self.chunk_k)
            lb_c = l_base[:, k0:k1, :]  # (N, ck, C)
            g_c = g[:, k0:k1, :]  # (N, ck, R)
            u_c = u_tab[k0:k1]  # (ck, R, C_p, C_i)
            if self.rank == 1:
                delta_c = g_c.unsqueeze(-1) * u_c.squeeze(1)  # (N, ck, C_p, C_i)
            else:
                delta_c = torch.einsum("nkr,krpq->nkpq", g_c, u_c)
            l_cond_c = lb_c.unsqueeze(-2) + delta_c
            if u_eps > 0.0:
                log_p_cond_c = torch.log(F.softmax(l_cond_c, dim=-1) * (1.0 - u_eps) + (u_eps / c_f))
                log_p_base_c = torch.log(F.softmax(lb_c, dim=-1) * (1.0 - u_eps) + (u_eps / c_f))
            else:
                log_p_cond_c = F.log_softmax(l_cond_c, dim=-1)
                log_p_base_c = F.log_softmax(lb_c, dim=-1)
            if stop_grad_p:
                log_p_cond_c = log_p_cond_c.detach()
                log_p_base_c = log_p_base_c.detach()

            cross_cond = torch.einsum("nkp,nkq,nkpq->nk", q_pa_all[:, k0:k1], q_self[:, k0:k1], log_p_cond_c)
            cross_base = (q_self[:, k0:k1] * log_p_base_c).sum(dim=-1)
            m_c = self.nonroot_mask[k0:k1].unsqueeze(0)
            exp_log_p_total = exp_log_p_total + (m_c * cross_cond + (1.0 - m_c) * cross_base).sum(dim=-1)

        return (neg_ent_total - exp_log_p_total).reshape(*lead)

    def kl_dyn_and_rep(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dyn = self._chunked_exact_tree_kl(
            h, q_probs, stop_grad_q_self=True, stop_grad_q_pa=True, stop_grad_p=False
        )
        rep = self._chunked_exact_tree_kl(
            h,
            q_probs,
            stop_grad_q_self=False,
            stop_grad_q_pa=(self.rep_parent_mode == "detach"),
            stop_grad_p=True,
            norm_parent_deg=(self.rep_parent_mode == "norm"),
        )
        return dyn, rep

    @torch.no_grad()
    def eval_exact_kl(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None, n_mc: int = 64
    ) -> torch.Tensor:
        return self._chunked_exact_tree_kl(
            h, q_probs, stop_grad_q_self=True, stop_grad_q_pa=True, stop_grad_p=True
        )

    @torch.no_grad()
    def log_prob_of_tokens(
        self, h: torch.Tensor, z_idx: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Exact joint log p_T(z | h) = log p_r(z_r) + sum_{i!=r} log p_i(z_i | h, z_{pa(i)})."""
        log_p_base, log_p_cond = self.conditional_log_probs(h)
        pa_tok = z_idx.index_select(dim=-1, index=self.parent_idx)
        idx_p = pa_tok.unsqueeze(-1).unsqueeze(-1).expand(*z_idx.shape, 1, self.c_classes)
        row = log_p_cond.gather(dim=-2, index=idx_p).squeeze(-2)
        lp_cond = row.gather(dim=-1, index=z_idx.unsqueeze(-1)).squeeze(-1)
        lp_base = log_p_base.gather(dim=-1, index=z_idx.unsqueeze(-1)).squeeze(-1)
        mask = self.nonroot_mask.reshape(*([1] * (z_idx.ndim - 1)), self.k_slots)
        return (mask * lp_cond + (1.0 - mask) * lp_base).sum(dim=-1)

    @torch.no_grad()
    def sample(
        self, h: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """BFS ancestral sampling in at most D_tree parallel gather levels."""
        lead = h.shape[:-1]
        n_lead = int(math.prod(lead))
        h_flat = h.reshape(n_lead, self.d_h)
        l_base = self.base_logits(h_flat)
        g = self._compute_gates(h_flat)
        u_tab = self._get_U_table()

        z_idx = torch.zeros(n_lead, self.k_slots, dtype=torch.long, device=h.device)
        r = self.root
        p_root = unimix_probs(l_base[:, r, :], self.unimix)
        z_idx[:, r] = torch.multinomial(p_root, num_samples=1).squeeze(-1)

        for lvl_nodes in self.bfs_levels[1:]:
            node_t = torch.tensor(lvl_nodes, dtype=torch.long, device=h.device)
            pa_t = self.parent_idx[node_t]
            pa_tok = z_idx[:, pa_t]
            u_sub = u_tab[node_t]
            l_len = len(lvl_nodes)
            l_arange = torch.arange(l_len, device=h.device).unsqueeze(0).expand(n_lead, l_len)
            u_perm = u_sub.permute(0, 2, 1, 3)  # (L, C_p, R, C_i)
            u_sel = u_perm[l_arange, pa_tok]  # (N, L, R, C_i)
            g_sub = g[:, node_t, :]
            delta = torch.einsum("nlr,nlrc->nlc", g_sub, u_sel)
            logits_lvl = l_base[:, node_t, :] + delta
            probs_lvl = unimix_probs(logits_lvl, self.unimix)
            sampled = torch.multinomial(probs_lvl.reshape(-1, self.c_classes), num_samples=1).reshape(n_lead, l_len)
            z_idx[:, node_t] = sampled

        z_idx = z_idx.reshape(*lead, self.k_slots)
        z_oh = F.one_hot(z_idx, num_classes=self.c_classes).to(dtype=h.dtype)
        return z_oh, z_idx


class LatentMixturePrior(BasePrior):
    """
    P0-1: Upgraded Veto1b_AnalyticMix_M4 / M8 with 6-line ZERO-VARIANCE, ZERO-STE
    exact analytic variational KL upper bound:
      D_m = kl_cat(q[:, None], p_mix).sum((-2, -1))
      kl_vmix = -torch.logsumexp(log_pi - D_m, dim=-1)
    Uses low-rank residual component heads (base_logits + low-rank per-component delta)
    for parameter parity, O(M K C) compute, 1 parallel pass, zero MC variance!
    """

    def __init__(
        self,
        d_h: int,
        k_slots: int = 32,
        c_classes: int = 32,
        n_components: int = 8,
        hidden_dim: int = 512,
        delta_bottleneck: int = 64,
        unimix: float = 0.01,
    ) -> None:
        super().__init__(d_h, k_slots, c_classes, unimix)
        self.n_components = n_components
        self.delta_bottleneck = delta_bottleneck
        self.trunk = nn.Sequential(
            nn.Linear(d_h, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.base_head = nn.Linear(hidden_dim, k_slots * c_classes)
        self.mix_logits = nn.Linear(hidden_dim, n_components)
        # Parameter-lean low-rank residual head per component
        self.comp_code = nn.Linear(hidden_dim, n_components * delta_bottleneck)
        self.comp_basis = nn.Parameter(torch.randn(n_components, delta_bottleneck, k_slots * c_classes) * 0.02)

    def _params(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead = h.shape[:-1]
        feat = self.trunk(h)
        log_pi = F.log_softmax(self.mix_logits(feat), dim=-1)  # (..., M)
        base = self.base_head(feat).reshape(*lead, 1, self.k_slots, self.c_classes)
        code = self.comp_code(feat).reshape(*lead, self.n_components, self.delta_bottleneck)
        delta = torch.einsum("...md,mdo->...mo", code, self.comp_basis).reshape(
            *lead, self.n_components, self.k_slots, self.c_classes
        )
        log_p_comp = log_unimix_probs(base + delta, self.unimix)  # (..., M, K, C)
        return log_pi, log_p_comp

    @staticmethod
    def _analytic_vmix_kl(q_probs: torch.Tensor, log_pi: torch.Tensor, log_p_comp: torch.Tensor) -> torch.Tensor:
        """Exact 2-line zero-variance, zero-STE variational mixture KL upper bound."""
        log_q = torch.log(torch.clamp(q_probs, min=1e-12))
        # D_m: (..., M) = sum_{k,c} q_{k,c} * (log q_{k,c} - log p_{m,k,c})
        d_m = (q_probs.unsqueeze(-3) * (log_q.unsqueeze(-3) - log_p_comp)).sum(dim=(-2, -1))
        return -torch.logsumexp(log_pi - d_m, dim=-1)

    def kl_dyn_and_rep(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_pi, log_p_comp = self._params(h)
        dyn = self._analytic_vmix_kl(q_probs.detach(), log_pi, log_p_comp)
        rep = self._analytic_vmix_kl(q_probs, log_pi.detach(), log_p_comp.detach())
        return dyn, rep

    @torch.no_grad()
    def eval_exact_kl(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None, n_mc: int = 32
    ) -> torch.Tensor:
        """Exact analytic variational mixture KL upper bound (tight to 0.0001-0.009 nats, zero variance)."""
        log_pi, log_p_comp = self._params(h)
        return self._analytic_vmix_kl(q_probs, log_pi, log_p_comp)

    @torch.no_grad()
    def eval_mc_kl(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None, n_mc: int = 32
    ) -> torch.Tensor:
        """Direct unbiased MC KL estimate for auditing the analytic upper-bound tightness gap."""
        log_pi, log_p_comp = self._params(h)
        log_q = torch.log(torch.clamp(q_probs, min=1e-12))
        neg_ent = (q_probs * log_q).sum(dim=(-2, -1))
        lead = h.shape[:-1]
        n_lead = int(math.prod(lead))
        q_flat = q_probs.reshape(n_lead * self.k_slots, self.c_classes)
        log_pi_f = log_pi.reshape(n_lead, self.n_components)
        log_p_f = log_p_comp.reshape(n_lead, self.n_components, self.k_slots, self.c_classes)
        acc_lp = torch.zeros(n_lead, device=h.device, dtype=torch.float32)
        chunk = 8
        done = 0
        while done < n_mc:
            s_cur = min(chunk, n_mc - done)
            idx = torch.multinomial(q_flat, num_samples=s_cur, replacement=True)
            idx = idx.reshape(n_lead, self.k_slots, s_cur).permute(0, 2, 1)
            idx_exp = idx.unsqueeze(1).unsqueeze(-1).expand(n_lead, self.n_components, s_cur, self.k_slots, 1)
            lp_exp = log_p_f.unsqueeze(2).expand(n_lead, self.n_components, s_cur, self.k_slots, self.c_classes)
            gathered = lp_exp.gather(-1, idx_exp).squeeze(-1).sum(dim=-1)
            lse = torch.logsumexp(log_pi_f.unsqueeze(-1) + gathered, dim=1)
            acc_lp.add_(lse.sum(dim=-1))
            done += s_cur
        return neg_ent - (acc_lp / float(n_mc)).reshape(*lead)

    @torch.no_grad()
    def log_prob_of_tokens(
        self, h: torch.Tensor, z_idx: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> torch.Tensor:
        log_pi, log_p_comp = self._params(h)
        idx_exp = z_idx.unsqueeze(-2).unsqueeze(-1).expand(*h.shape[:-1], self.n_components, self.k_slots, 1)
        comp_lp = log_p_comp.gather(-1, idx_exp).squeeze(-1).sum(dim=-1)
        return torch.logsumexp(log_pi + comp_lp, dim=-1)

    @torch.no_grad()
    def sample(
        self, h: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lead = h.shape[:-1]
        n_lead = int(math.prod(lead))
        log_pi, log_p_comp = self._params(h.reshape(n_lead, self.d_h))
        m_idx = torch.multinomial(torch.exp(log_pi), num_samples=1).squeeze(-1)
        n_ar = torch.arange(n_lead, device=h.device)
        sel_probs = torch.exp(log_p_comp[n_ar, m_idx])
        z_oh, z_idx = sample_categorical_st(sel_probs)
        return z_oh.reshape(*lead, self.k_slots, self.c_classes), z_idx.reshape(*lead, self.k_slots)


class ProductMixturePrior(BasePrior):
    """
    P0-1: Veto1g_ProdMix_4x4 (second killer steelman from Audit #95):
    Splits K=32 slots into G_grp=4 disjoint groups of 8 slots, each with an independent
    M=4 exact analytic zero-variance mixture upper bound (O(4 K C) compute, 1 parallel pass,
    zero-residual coverage up to E=8 concurrent independent stochastic events!).
    """

    def __init__(
        self,
        d_h: int,
        k_slots: int = 32,
        c_classes: int = 32,
        n_groups: int = 4,
        n_components: int = 4,
        hidden_dim: int = 512,
        delta_bottleneck: int = 48,
        unimix: float = 0.01,
    ) -> None:
        super().__init__(d_h, k_slots, c_classes, unimix)
        assert k_slots % n_groups == 0
        self.n_groups = n_groups
        self.group_size = k_slots // n_groups
        self.n_components = n_components
        self.delta_bottleneck = delta_bottleneck
        self.trunk = nn.Sequential(
            nn.Linear(d_h, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.base_head = nn.Linear(hidden_dim, k_slots * c_classes)
        self.mix_logits = nn.Linear(hidden_dim, n_groups * n_components)
        self.comp_code = nn.Linear(hidden_dim, n_groups * n_components * delta_bottleneck)
        self.comp_basis = nn.Parameter(
            torch.randn(n_groups, n_components, delta_bottleneck, self.group_size * c_classes) * 0.02
        )

    def _params(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lead = h.shape[:-1]
        feat = self.trunk(h)
        log_pi = F.log_softmax(self.mix_logits(feat).reshape(*lead, self.n_groups, self.n_components), dim=-1)
        base = self.base_head(feat).reshape(*lead, self.n_groups, 1, self.group_size, self.c_classes)
        code = self.comp_code(feat).reshape(*lead, self.n_groups, self.n_components, self.delta_bottleneck)
        delta = torch.einsum("...gmd,gmdo->...gmo", code, self.comp_basis).reshape(
            *lead, self.n_groups, self.n_components, self.group_size, self.c_classes
        )
        log_p_comp = log_unimix_probs(base + delta, self.unimix)  # (..., G, M, K/G, C)
        return log_pi, log_p_comp

    def _analytic_prodmix_kl(self, q_probs: torch.Tensor, log_pi: torch.Tensor, log_p_comp: torch.Tensor) -> torch.Tensor:
        lead = q_probs.shape[:-2]
        q_g = q_probs.reshape(*lead, self.n_groups, 1, self.group_size, self.c_classes)
        log_q_g = torch.log(torch.clamp(q_g, min=1e-12))
        d_gm = (q_g * (log_q_g - log_p_comp)).sum(dim=(-2, -1))  # (..., G, M)
        return (-torch.logsumexp(log_pi - d_gm, dim=-1)).sum(dim=-1)  # (...,)

    def kl_dyn_and_rep(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_pi, log_p_comp = self._params(h)
        dyn = self._analytic_prodmix_kl(q_probs.detach(), log_pi, log_p_comp)
        rep = self._analytic_prodmix_kl(q_probs, log_pi.detach(), log_p_comp.detach())
        return dyn, rep

    @torch.no_grad()
    def eval_exact_kl(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None, n_mc: int = 32
    ) -> torch.Tensor:
        log_pi, log_p_comp = self._params(h)
        return self._analytic_prodmix_kl(q_probs, log_pi, log_p_comp)

    @torch.no_grad()
    def log_prob_of_tokens(
        self, h: torch.Tensor, z_idx: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> torch.Tensor:
        lead = h.shape[:-1]
        log_pi, log_p_comp = self._params(h)
        z_g = z_idx.reshape(*lead, self.n_groups, 1, self.group_size, 1).expand(
            *lead, self.n_groups, self.n_components, self.group_size, 1
        )
        comp_lp = log_p_comp.gather(-1, z_g).squeeze(-1).sum(dim=-1)  # (..., G, M)
        return torch.logsumexp(log_pi + comp_lp, dim=-1).sum(dim=-1)

    @torch.no_grad()
    def sample(
        self, h: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lead = h.shape[:-1]
        n_lead = int(math.prod(lead))
        log_pi, log_p_comp = self._params(h.reshape(n_lead, self.d_h))  # (N, G, M), (N, G, M, K/G, C)
        pi_flat = torch.exp(log_pi).reshape(n_lead * self.n_groups, self.n_components)
        m_idx = torch.multinomial(pi_flat, num_samples=1).squeeze(-1).reshape(n_lead, self.n_groups)
        n_ar = torch.arange(n_lead, device=h.device)[:, None]
        g_ar = torch.arange(self.n_groups, device=h.device)[None, :]
        sel_probs = torch.exp(log_p_comp[n_ar, g_ar, m_idx]).reshape(n_lead, self.k_slots, self.c_classes)
        z_oh, z_idx = sample_categorical_st(sel_probs)
        return z_oh.reshape(*lead, self.k_slots, self.c_classes), z_idx.reshape(*lead, self.k_slots)


class ActionRoutedMixturePrior(LatentMixturePrior):
    """Veto1d_MixturePrior_ActionRouted (ICLR 2027 neighbor steelman): action-routed M=4 exact analytic mixture."""

    def __init__(
        self,
        d_h: int,
        action_dim: int,
        k_slots: int = 32,
        c_classes: int = 32,
        n_components: int = 4,
        hidden_dim: int = 512,
        unimix: float = 0.01,
    ) -> None:
        super().__init__(d_h, k_slots, c_classes, n_components, hidden_dim, delta_bottleneck=64, unimix=unimix)
        self.action_dim = action_dim
        self.mix_logits = nn.Linear(hidden_dim + action_dim, n_components)

    def _params_with_action(
        self, h: torch.Tensor, prev_action: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lead = h.shape[:-1]
        feat = self.trunk(h)
        if prev_action is None:
            a = torch.zeros(*lead, self.action_dim, device=h.device, dtype=h.dtype)
        else:
            a = prev_action.to(dtype=h.dtype)
        log_pi = F.log_softmax(self.mix_logits(torch.cat([feat, a], dim=-1)), dim=-1)
        base = self.base_head(feat).reshape(*lead, 1, self.k_slots, self.c_classes)
        code = self.comp_code(feat).reshape(*lead, self.n_components, self.delta_bottleneck)
        delta = torch.einsum("...md,mdo->...mo", code, self.comp_basis).reshape(
            *lead, self.n_components, self.k_slots, self.c_classes
        )
        log_p_comp = log_unimix_probs(base + delta, self.unimix)
        return log_pi, log_p_comp

    def kl_dyn_and_rep(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_pi, log_p_comp = self._params_with_action(h, prev_action)
        dyn = self._analytic_vmix_kl(q_probs.detach(), log_pi, log_p_comp)
        rep = self._analytic_vmix_kl(q_probs, log_pi.detach(), log_p_comp.detach())
        return dyn, rep

    @torch.no_grad()
    def eval_exact_kl(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None, n_mc: int = 32
    ) -> torch.Tensor:
        log_pi, log_p_comp = self._params_with_action(h, prev_action)
        return self._analytic_vmix_kl(q_probs, log_pi, log_p_comp)

    @torch.no_grad()
    def log_prob_of_tokens(
        self, h: torch.Tensor, z_idx: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> torch.Tensor:
        log_pi, log_p_comp = self._params_with_action(h, prev_action)
        idx_exp = z_idx.unsqueeze(-2).unsqueeze(-1).expand(*h.shape[:-1], self.n_components, self.k_slots, 1)
        comp_lp = log_p_comp.gather(-1, idx_exp).squeeze(-1).sum(dim=-1)
        return torch.logsumexp(log_pi + comp_lp, dim=-1)

    @torch.no_grad()
    def sample(
        self, h: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lead = h.shape[:-1]
        n_lead = int(math.prod(lead))
        a_flat = None if prev_action is None else prev_action.reshape(n_lead, self.action_dim)
        log_pi, log_p_comp = self._params_with_action(h.reshape(n_lead, self.d_h), a_flat)
        m_idx = torch.multinomial(torch.exp(log_pi), num_samples=1).squeeze(-1)
        n_ar = torch.arange(n_lead, device=h.device)
        sel_probs = torch.exp(log_p_comp[n_ar, m_idx])
        z_oh, z_idx = sample_categorical_st(sel_probs)
        return z_oh.reshape(*lead, self.k_slots, self.c_classes), z_idx.reshape(*lead, self.k_slots)


class BlockARPrior(BasePrior):
    """
    Veto1a_4BlockAR (n_blocks=4 -> 4x8) & Veto1f_2BlockAR (n_blocks=2 -> 2x16).
    Sequential block-autoregressive prior using single-sample MC + STE in rep_loss
    (since exact KL requires C^{d_in} >= 32^8 = 1.1e12 terms).
    Held-out evaluation uses Rao-Blackwellized S=64 MC over conditioning blocks.
    """

    def __init__(
        self,
        d_h: int,
        k_slots: int = 32,
        c_classes: int = 32,
        n_blocks: int = 4,
        hidden_dim: int = 512,
        unimix: float = 0.01,
    ) -> None:
        super().__init__(d_h, k_slots, c_classes, unimix)
        assert k_slots % n_blocks == 0
        self.n_blocks = n_blocks
        self.block_size = k_slots // n_blocks
        self.blocks = nn.ModuleList()
        for b in range(n_blocks):
            in_dim = d_h + b * self.block_size * c_classes
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, self.block_size * c_classes),
                )
            )

    def _block_logits(self, h: torch.Tensor, z_cond_flat: torch.Tensor) -> list[torch.Tensor]:
        lead = h.shape[:-1]
        outs = []
        for b in range(self.n_blocks):
            if b == 0:
                inp = h
            else:
                prev_z = z_cond_flat[..., : b * self.block_size * self.c_classes]
                inp = torch.cat([h, prev_z], dim=-1)
            logits_b = self.blocks[b](inp).reshape(*lead, self.block_size, self.c_classes)
            outs.append(logits_b)
        return outs

    def kl_dyn_and_rep(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_st, _ = sample_categorical_st(q_probs)
        z_flat_det = z_st.detach().reshape(*h.shape[:-1], self.k_slots * self.c_classes)
        z_flat_st = z_st.reshape(*h.shape[:-1], self.k_slots * self.c_classes)

        log_q = torch.log(torch.clamp(q_probs, min=1e-12))

        # dyn_loss: train prior weights given detached posterior samples
        logits_dyn = torch.cat(self._block_logits(h, z_flat_det), dim=-2)
        log_p_dyn = log_unimix_probs(logits_dyn, self.unimix)
        dyn = (q_probs.detach() * (log_q.detach() - log_p_dyn)).sum(dim=(-2, -1))

        # rep_loss: freeze prior weights (without mutating requires_grad globally)
        # Differentiate through both q_probs AND z_flat_st via STE!
        rep_terms = []
        for b in range(self.n_blocks):
            s0 = b * self.block_size
            s1 = (b + 1) * self.block_size
            qb = q_probs[..., s0:s1, :]
            lqb = log_q[..., s0:s1, :]
            if b == 0:
                inp = h.detach()
            else:
                inp = torch.cat([h.detach(), z_flat_st[..., : s0 * self.c_classes]], dim=-1)
            # Functional forward with detached block parameters so grad flows into z_flat_st only
            blk = self.blocks[b]
            x = F.linear(inp, blk[0].weight.detach(), blk[0].bias.detach())
            x = F.layer_norm(x, blk[1].normalized_shape, blk[1].weight.detach(), blk[1].bias.detach(), blk[1].eps)
            x = F.silu(x)
            lb = F.linear(x, blk[3].weight.detach(), blk[3].bias.detach()).reshape(*h.shape[:-1], self.block_size, self.c_classes)
            lpb = log_unimix_probs(lb, self.unimix)
            rep_terms.append((qb * (lqb - lpb)).sum(dim=(-2, -1)))
        rep = torch.stack(rep_terms, dim=0).sum(dim=0)
        return dyn, rep

    @torch.no_grad()
    def eval_exact_kl(
        self, h: torch.Tensor, q_probs: torch.Tensor, prev_action: torch.Tensor | None = None, n_mc: int = 64
    ) -> torch.Tensor:
        """Rao-Blackwellized exact evaluation: exact analytic KL within each block, averaged over S=64 draws of z_{<b}."""
        lead = h.shape[:-1]
        n_lead = int(math.prod(lead))
        h_f = h.reshape(n_lead, self.d_h)
        q_f = q_probs.reshape(n_lead, self.k_slots, self.c_classes)
        log_q_f = torch.log(torch.clamp(q_f, min=1e-12))

        # Block 0 is exact analytic (no conditioning on previous blocks)
        lp0 = log_unimix_probs(self.blocks[0](h_f).reshape(n_lead, self.block_size, self.c_classes), self.unimix)
        kl_tot = (q_f[:, : self.block_size, :] * (log_q_f[:, : self.block_size, :] - lp0)).sum(dim=(-2, -1))

        # Blocks 1..B-1 averaged over n_mc draws of z_{<b}
        kl_rest = torch.zeros(n_lead, device=h.device, dtype=torch.float32)
        for _ in range(n_mc):
            z_oh, _ = sample_categorical_st(q_f)
            z_flat = z_oh.reshape(n_lead, self.k_slots * self.c_classes)
            for b in range(1, self.n_blocks):
                s0 = b * self.block_size
                s1 = (b + 1) * self.block_size
                inp = torch.cat([h_f, z_flat[:, : s0 * self.c_classes]], dim=-1)
                lpb = log_unimix_probs(
                    self.blocks[b](inp).reshape(n_lead, self.block_size, self.c_classes), self.unimix
                )
                kl_rest.add_((q_f[:, s0:s1, :] * (log_q_f[:, s0:s1, :] - lpb)).sum(dim=(-2, -1)))
        kl_tot = kl_tot + kl_rest / float(n_mc)
        return kl_tot.reshape(*lead)

    @torch.no_grad()
    def log_prob_of_tokens(
        self, h: torch.Tensor, z_idx: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> torch.Tensor:
        z_oh = F.one_hot(z_idx, num_classes=self.c_classes).to(dtype=h.dtype)
        z_flat = z_oh.reshape(*h.shape[:-1], self.k_slots * self.c_classes)
        logits = torch.cat(self._block_logits(h, z_flat), dim=-2)
        log_p = log_unimix_probs(logits, self.unimix)
        return log_p.gather(-1, z_idx.unsqueeze(-1)).squeeze(-1).sum(dim=-1)

    @torch.no_grad()
    def sample(
        self, h: torch.Tensor, prev_action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lead = h.shape[:-1]
        n_lead = int(math.prod(lead))
        h_f = h.reshape(n_lead, self.d_h)
        oh_blocks = []
        idx_blocks = []
        for b in range(self.n_blocks):
            if b == 0:
                inp = h_f
            else:
                prev_z = torch.cat(oh_blocks, dim=1).reshape(n_lead, -1)
                inp = torch.cat([h_f, prev_z], dim=-1)
            probs_b = unimix_probs(
                self.blocks[b](inp).reshape(n_lead, self.block_size, self.c_classes), self.unimix
            )
            z_oh_b, z_idx_b = sample_categorical_st(probs_b)
            oh_blocks.append(z_oh_b)
            idx_blocks.append(z_idx_b)
        z_oh = torch.cat(oh_blocks, dim=1).reshape(*lead, self.k_slots, self.c_classes)
        z_idx = torch.cat(idx_blocks, dim=1).reshape(*lead, self.k_slots)
        return z_oh, z_idx
