#!/usr/bin/env python3
"""
Public Benchmark Loaders for AR102-06 Stage-0a (Native FP64):
  - Suite 1 (Primary): Stanford 3D Bunny real scan point clouds (35,947 vertices),
                       W2^2 & non-quadratic W1 ground costs, m in {1024..16384}.
  - Suite 2 (Primary): CIFAR-100 real 2-level superclass->class Tree-MMOT (d=64 PCA),
                       native non-square leaf edges (m_u=2048/4096 x n_leaf=500).
  - Suite 3 (Secondary boundary control): 2D regular grid (64^2=4096, K=10).
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.decomposition import PCA

from treebary_core import TreeEdge, TreeProblem


def load_stanford_bunny_vertices(data_dir: str) -> np.ndarray:
    """Parse real Stanford 3D Bunny ASCII PLY (bun_zipper.ply -> 35,947 x 3 float64)."""
    ply_path = os.path.join(data_dir, "bunny", "reconstruction", "bun_zipper.ply")
    if not os.path.exists(ply_path):
        raise FileNotFoundError(f"Missing Stanford Bunny PLY at {ply_path}")
    n_verts = 0
    with open(ply_path, "r", encoding="utf-8", errors="ignore") as f:
        while True:
            line = f.readline()
            if not line:
                break
            if line.startswith("element vertex"):
                n_verts = int(line.split()[-1])
            if line.strip() == "end_header":
                break
        verts = np.empty((n_verts, 3), dtype=np.float64)
        for i in range(n_verts):
            parts = f.readline().split()
            verts[i, 0] = float(parts[0])
            verts[i, 1] = float(parts[1])
            verts[i, 2] = float(parts[2])
    # Normalize bounding box to [0.05, 0.95]^3 preserving aspect ratio
    vmin = verts.min(axis=0)
    span = (verts.max(axis=0) - vmin).max()
    verts = 0.05 + 0.90 * (verts - vmin) / span
    return verts


def make_stanford_bunny_problem(
    name: str,
    data_dir: str,
    K: int,
    m: int,
    n: int,
    seed: int,
    device: torch.device,
    cost_type: str = "sq_l2",
) -> TreeProblem:
    """Real Stanford 3D Bunny point-cloud exact Wasserstein barycenter (K marginals, 3D)."""
    verts = load_stanford_bunny_vertices(data_dir)
    rng = np.random.default_rng(seed)
    total_v = verts.shape[0]

    # Candidate barycenter support: real Bunny vertices (subsampled without replacement if m <= total_v)
    idx0 = rng.choice(total_v, size=m, replace=(m > total_v))
    x0 = verts[idx0].copy()
    if m > total_v:
        x0 += rng.normal(0.0, 0.002, size=x0.shape)
    coords: List[torch.Tensor] = [torch.tensor(x0, dtype=torch.float64, device=device)]

    leaf_mu: Dict[int, torch.Tensor] = {}
    edges: List[TreeEdge] = []
    raw_w = rng.uniform(0.8, 1.2, size=K)
    weights = raw_w / raw_w.sum()

    center = verts.mean(axis=0, keepdims=True)
    for k in range(K):
        node_id = k + 1
        idx_k = rng.choice(total_v, size=n, replace=(n > total_v))
        xk = verts[idx_k] - center
        # Smooth 3D rigid rotation (+-15 deg) + mild anisotropic scaling (realistic shape variation)
        angles = rng.uniform(-0.26, 0.26, size=3)
        cx, sx = np.cos(angles[0]), np.sin(angles[0])
        cy, sy = np.cos(angles[1]), np.sin(angles[1])
        cz, sz = np.cos(angles[2]), np.sin(angles[2])
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        scale = rng.uniform(0.90, 1.10, size=(1, 3))
        shift = rng.uniform(-0.04, 0.04, size=(1, 3))
        xk = (xk * scale) @ (Rz @ Ry @ Rx).T + center + shift
        coords.append(torch.tensor(xk, dtype=torch.float64, device=device))

        # Smooth spatially varying density across real scan surface
        dir_v = rng.normal(size=(3,))
        dir_v /= np.linalg.norm(dir_v) + 1e-12
        proj = (xk - center) @ dir_v
        mu = np.exp(1.5 * proj)
        mu = mu / mu.sum()
        leaf_mu[node_id] = torch.tensor(mu, dtype=torch.float64, device=device)
        edges.append(
            TreeEdge(
                edge_id=k,
                parent=0,
                child=node_id,
                weight=float(weights[k]),
                cost_type=cost_type,
            )
        )

    return TreeProblem(
        name=name,
        num_nodes=K + 1,
        root=0,
        int_nodes=[0],
        leaf_nodes=list(range(1, K + 1)),
        edges=edges,
        coords=coords,
        leaf_mu=leaf_mu,
        device=device,
    )


_CIFAR_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def load_cifar100_pca64(data_dir: str, dim: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real CIFAR-100 train split (50,000 samples, 20 coarse x 5 fine = 100 classes, 500/class)
    and project to unit-scale d-dim PCA features (cached on disk as .npz for fast reload).
    """
    key = f"{data_dir}_{dim}"
    if key in _CIFAR_CACHE:
        return _CIFAR_CACHE[key]

    cache_npz = os.path.join(data_dir, f"cifar100_pca{dim}_fp64.npz")
    if os.path.exists(cache_npz):
        z = np.load(cache_npz)
        out = (z["X"], z["coarse_labels"], z["fine_labels"])
        _CIFAR_CACHE[key] = out
        return out

    train_pkl = os.path.join(data_dir, "cifar-100-python", "train")
    if not os.path.exists(train_pkl):
        raise FileNotFoundError(f"Missing CIFAR-100 train file at {train_pkl}")
    with open(train_pkl, "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    X_raw = batch[b"data"].astype(np.float64) / 255.0
    coarse = np.array(batch[b"coarse_labels"], dtype=np.int64)
    fine = np.array(batch[b"fine_labels"], dtype=np.int64)

    pca = PCA(n_components=dim, random_state=101)
    X_pca = pca.fit_transform(X_raw).astype(np.float64)
    # Normalize RMS radius to ~0.5 so squared L2 distances are O(0.5)
    rms = np.sqrt(np.mean(np.sum(X_pca * X_pca, axis=1)))
    X_pca = X_pca / (2.0 * rms)

    np.savez(cache_npz, X=X_pca, coarse_labels=coarse, fine_labels=fine)
    out = (X_pca, coarse, fine)
    _CIFAR_CACHE[key] = out
    return out


def make_cifar100_tree_problem(
    name: str,
    data_dir: str,
    n_superclasses: int,
    m_internal: int,
    n_leaf_cap: int,
    dim: int,
    seed: int,
    device: torch.device,
    cost_type: str = "sq_l2",
) -> TreeProblem:
    """Real CIFAR-100 2-level hierarchical Tree-MMOT (root -> superclasses -> fine classes).
    Native non-square leaf edges: m_internal (e.g., 2048/4096) x n_leaf (up to 500 real samples/class).
    """
    X, coarse, fine = load_cifar100_pca64(data_dir, dim=dim)
    rng = np.random.default_rng(seed)

    # Select first n_superclasses superclasses; each has 5 fine classes of 500 samples each
    chosen_sc = list(range(n_superclasses))
    sc_to_fines: Dict[int, List[int]] = {}
    all_selected_idx: List[np.ndarray] = []
    for sc in chosen_sc:
        mask_sc = coarse == sc
        fines = sorted(np.unique(fine[mask_sc]).tolist())
        sc_to_fines[sc] = fines
        all_selected_idx.append(np.where(mask_sc)[0])
    pool_all = np.concatenate(all_selected_idx)

    # Node IDs:
    #   0: global root barycenter (internal)
    #   1 .. n_sc: superclass barycenters (internal)
    #   n_sc+1 .. : fine class leaves (5 * n_sc leaves)
    int_nodes = [0] + list(range(1, n_superclasses + 1))
    coords: List[torch.Tensor] = []

    # Root candidate support: sampled from all selected classes
    root_idx = rng.choice(pool_all, size=m_internal, replace=(m_internal > pool_all.size))
    coords.append(torch.tensor(X[root_idx], dtype=torch.float64, device=device))

    # Superclass candidate supports: sampled from that superclass (or union with global if m_internal > 2500)
    for sc in chosen_sc:
        sc_pool = np.where(coarse == sc)[0]
        if m_internal <= sc_pool.size:
            idx_u = rng.choice(sc_pool, size=m_internal, replace=False)
            xu = X[idx_u]
        else:
            # Take all 2500 samples of superclass + extra global candidates for larger m_internal
            extra_n = m_internal - sc_pool.size
            extra_idx = rng.choice(pool_all, size=extra_n, replace=(extra_n > pool_all.size))
            xu = np.concatenate([X[sc_pool], X[extra_idx]], axis=0)
        coords.append(torch.tensor(xu, dtype=torch.float64, device=device))

    # Fine class leaves
    leaf_nodes: List[int] = []
    leaf_mu: Dict[int, torch.Tensor] = {}
    edges_raw: List[Tuple[int, int]] = []
    for sc_pos, sc in enumerate(chosen_sc):
        sc_node = sc_pos + 1
        edges_raw.append((0, sc_node))

    cur_node = n_superclasses + 1
    for sc_pos, sc in enumerate(chosen_sc):
        sc_node = sc_pos + 1
        for fc in sc_to_fines[sc]:
            fc_pool = np.where(fine == fc)[0]
            take = min(n_leaf_cap, fc_pool.size)
            idx_l = rng.choice(fc_pool, size=take, replace=False)
            coords.append(torch.tensor(X[idx_l], dtype=torch.float64, device=device))
            mu = np.full(take, 1.0 / float(take), dtype=np.float64)
            leaf_mu[cur_node] = torch.tensor(mu, dtype=torch.float64, device=device)
            leaf_nodes.append(cur_node)
            edges_raw.append((sc_node, cur_node))
            cur_node += 1

    # Non-uniform positive edge weights (root-to-superclass slightly heavier than leaf edges)
    n_e = len(edges_raw)
    w_raw = np.array(
        [1.5 if p == 0 else 1.0 for (p, _) in edges_raw], dtype=np.float64
    ) * rng.uniform(0.85, 1.15, size=n_e)
    w_raw /= w_raw.sum()
    edges = [
        TreeEdge(edge_id=i, parent=p, child=c, weight=float(w_raw[i]), cost_type=cost_type)
        for i, (p, c) in enumerate(edges_raw)
    ]

    return TreeProblem(
        name=name,
        num_nodes=cur_node,
        root=0,
        int_nodes=int_nodes,
        leaf_nodes=leaf_nodes,
        edges=edges,
        coords=coords,
        leaf_mu=leaf_mu,
        device=device,
    )


def make_grid2d_problem(
    name: str,
    grid_side: int,
    K: int,
    seed: int,
    device: torch.device,
    cost_type: str = "sq_l2",
) -> TreeProblem:
    """Secondary boundary control: 2D regular grid (grid_side^2 points, K marginals, DOTmark-style)."""
    rng = np.random.default_rng(seed)
    g = np.linspace(0.0, 1.0, grid_side, dtype=np.float64)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    pts = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)
    m = grid_side * grid_side
    coords = [torch.tensor(pts, dtype=torch.float64, device=device) for _ in range(K + 1)]
    leaf_mu: Dict[int, torch.Tensor] = {}
    edges: List[TreeEdge] = []
    w = 1.0 / float(K)

    for k in range(K):
        # Multi-modal smooth mixture density on 2D grid (Cauchy/Gaussian blobs like DOTmark)
        n_blobs = 4
        dens = np.full(m, 1e-4, dtype=np.float64)
        for _ in range(n_blobs):
            c = rng.uniform(0.18, 0.82, size=(1, 2))
            sig = rng.uniform(0.05, 0.14)
            amp = rng.uniform(0.5, 1.5)
            d2 = np.sum((pts - c) ** 2, axis=1)
            dens += amp * np.exp(-0.5 * d2 / (sig * sig))
        dens /= dens.sum()
        leaf_mu[k + 1] = torch.tensor(dens, dtype=torch.float64, device=device)
        edges.append(TreeEdge(edge_id=k, parent=0, child=k + 1, weight=w, cost_type=cost_type))

    return TreeProblem(
        name=name,
        num_nodes=K + 1,
        root=0,
        int_nodes=[0],
        leaf_nodes=list(range(1, K + 1)),
        edges=edges,
        coords=coords,
        leaf_mu=leaf_mu,
        device=device,
    )
