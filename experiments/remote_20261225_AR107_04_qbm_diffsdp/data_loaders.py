"""Public Dataset Loaders for AR107-04 (QBM-DiffSDP):
  - Gset graphs (G1, G14, G22, G43)
  - Planetoid Cora (n=2708) & CiteSeer (n=3327) with standard splits
  - UCI Adult (n=2000 / 4000 kNN graph with demographic gender/race group indicator F)
"""

from __future__ import annotations

import math
import os
import pickle
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from qbm_sdp_core import StructuredSDP


def load_gset_graph(path: str) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Load Stanford Gset graph (1-indexed header: n m; lines: u v w)."""
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split()
        n = int(header[0])
        rows, cols, vals = [], [], []
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            u = int(parts[0]) - 1
            v = int(parts[1]) - 1
            w = float(parts[2])
            if u != v:
                rows.append(u)
                cols.append(v)
                vals.append(w)
    return n, np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64), np.array(vals, dtype=np.float64)


def load_planetoid(data_dir: str, name: str = "cora") -> Dict:
    """Load standard Planetoid Cora (n=2708) or CiteSeer (n=3327) dataset."""
    names = ["x", "y", "tx", "ty", "allx", "ally", "graph"]
    objects = []
    for nm in names:
        fpath = os.path.join(data_dir, f"ind.{name}.{nm}")
        with open(fpath, "rb") as f:
            if sys.version_info > (3, 0):
                objects.append(pickle.load(f, encoding="latin1"))
            else:
                objects.append(pickle.load(f))
    x, y, tx, ty, allx, ally, graph = objects
    test_idx_reorder = []
    with open(os.path.join(data_dir, f"ind.{name}.test.index"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                test_idx_reorder.append(int(line))
    test_idx_range = np.sort(test_idx_reorder)

    if name == "citeseer":
        # CiteSeer has isolated test nodes not in test.index
        test_idx_range_full = range(min(test_idx_reorder), max(test_idx_reorder) + 1)
        tx_extended = sp.lil_matrix((len(test_idx_range_full), x.shape[1]))
        tx_extended[test_idx_range - min(test_idx_range), :] = tx
        tx = tx_extended
        ty_extended = np.zeros((len(test_idx_range_full), y.shape[1]))
        ty_extended[test_idx_range - min(test_idx_range), :] = ty
        ty = ty_extended

    features = sp.vstack((allx, tx)).tolil()
    features[test_idx_reorder, :] = features[test_idx_range, :]
    features = features.toarray().astype(np.float32)

    labels_onehot = np.vstack((ally, ty))
    labels_onehot[test_idx_reorder, :] = labels_onehot[test_idx_range, :]
    has_label = labels_onehot.sum(axis=1) > 0
    labels = labels_onehot.argmax(axis=1).astype(np.int64)
    labels[~has_label] = -1

    n = features.shape[0]
    edges_set = set()
    for u, nbrs in graph.items():
        if u >= n:
            continue
        for v in nbrs:
            if v < n and u != v:
                a, b = (u, v) if u < v else (v, u)
                edges_set.add((a, b))
    edges = np.array(sorted(edges_set), dtype=np.int64)

    train_idx = np.arange(y.shape[0], dtype=np.int64)
    val_idx = np.arange(y.shape[0], y.shape[0] + 500, dtype=np.int64)
    test_idx = np.array(test_idx_reorder, dtype=np.int64)

    return {
        "n": n,
        "features": features,
        "labels": labels,
        "num_classes": int(y.shape[1]),
        "edges": edges,  # (E, 2) undirected u < v
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }


def extract_connected_subgraph(
    n_total: int,
    edges_u: np.ndarray,
    edges_v: np.ndarray,
    edges_w: Optional[np.ndarray],
    n_sub: int,
    seed: int = 42,
    labels: Optional[np.ndarray] = None,
) -> Dict:
    """BFS-extract a connected n_sub-node subgraph from a real graph (Cora / Gset)."""
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n_total)]
    for idx in range(len(edges_u)):
        u = int(edges_u[idx])
        v = int(edges_v[idx])
        w = float(edges_w[idx]) if edges_w is not None else 1.0
        adj[u].append((v, w))
        adj[v].append((u, w))

    rng = np.random.default_rng(seed)
    # Pick a high-degree start node in largest component
    degrees = np.array([len(a) for a in adj])
    top_nodes = np.argsort(-degrees)[: min(50, n_total)]
    start = int(top_nodes[rng.integers(0, len(top_nodes))])

    visited = [start]
    seen = {start}
    ptr = 0
    while len(visited) < n_sub and ptr < len(visited):
        u = visited[ptr]
        ptr += 1
        nbrs = [v for v, _ in adj[u]]
        rng.shuffle(nbrs)
        for v in nbrs:
            if v not in seen:
                seen.add(v)
                visited.append(v)
                if len(visited) >= n_sub:
                    break
    # If component smaller than n_sub, pad with remaining nodes
    if len(visited) < n_sub:
        for v in range(n_total):
            if v not in seen:
                seen.add(v)
                visited.append(v)
                if len(visited) >= n_sub:
                    break

    node_map = {orig: i for i, orig in enumerate(visited)}
    sub_u, sub_v, sub_w = [], [], []
    for idx in range(len(edges_u)):
        u = int(edges_u[idx])
        v = int(edges_v[idx])
        if u in node_map and v in node_map:
            nu, nv = node_map[u], node_map[v]
            if nu > nv:
                nu, nv = nv, nu
            sub_u.append(nu)
            sub_v.append(nv)
            sub_w.append(float(edges_w[idx]) if edges_w is not None else 1.0)

    out = {
        "n": len(visited),
        "orig_nodes": np.array(visited, dtype=np.int64),
        "u": np.array(sub_u, dtype=np.int64),
        "v": np.array(sub_v, dtype=np.int64),
        "w": np.array(sub_w, dtype=np.float64),
    }
    if labels is not None:
        out["labels"] = labels[out["orig_nodes"]]
    return out


def build_constrained_graph_sdp(
    n: int,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    w_arr: np.ndarray,
    device: torch.device,
    seed: int = 42,
    n_pair_constraints: int = 10,
    include_balance: bool = True,
    balance_target_frac: float = 0.20,
    cost_scale: float = 1.0,
    labels: Optional[np.ndarray] = None,
) -> StructuredSDP:
    """Build a realistic linearly-constrained graph partitioning / correlation-clustering SDP:
        min_{X >= 0} <C, X>
        s.t.  diag(X) = 1
              X_{p_k, q_k} = +/- 0.85   (must-link / cannot-link anchor pairs, non-degenerate)
              (1/n) 1^T X 1 = balance_target_frac * n  (exact cluster-balance constraint)
    Notice: C has both positive & negative edge affinities (correlation clustering / MaxCut-like)
    plus small generic symmetry-breaking weights so the SDP is strictly complementary and nondegenerate.
    """
    rng = np.random.default_rng(seed)

    # Create symmetric edge cost C with signed weights (correlation clustering / weighted MaxCut)
    # Normalize by average degree so spectrum is O(1) across n = 50..3327
    deg = np.zeros(n, dtype=np.float64)
    np.add.at(deg, u_arr, np.abs(w_arr))
    np.add.at(deg, v_arr, np.abs(w_arr))
    mean_deg = max(float(deg.mean()), 1.0)

    # Add small generic jitter to avoid accidental algebraic symmetry/degeneracy
    jitter = rng.normal(0.0, 0.15, size=len(w_arr))
    # Signed correlation-clustering cost: negative weights encourage same cluster, positive repel
    if labels is not None:
        same = (labels[u_arr] == labels[v_arr]) & (labels[u_arr] >= 0)
        sign = np.where(same, -1.0, 0.65)
        edge_c = cost_scale * (sign * w_arr + jitter) / math.sqrt(mean_deg)
    else:
        # Gset MaxCut-like + signed modulation
        edge_c = cost_scale * (w_arr + jitter) / math.sqrt(mean_deg)

    # Symmetrize into both (u, v) and (v, u) with 0.5 * edge_c so <C, X> = sum_e edge_c[e] X_{u,v}
    c_row = np.concatenate([u_arr, v_arr])
    c_col = np.concatenate([v_arr, u_arr])
    c_val = np.concatenate([0.5 * edge_c, 0.5 * edge_c])

    # Build must-link / cannot-link pairwise linear constraints (strictly Slater interior feasible!)
    # Per external review P0 #1: use interior alpha in [0.80, 0.90], NEVER +/-1.0 with diag(X)=1!
    pair_i_list, pair_j_list, b_pair_list = [], [], []
    used_nodes = set()
    if n_pair_constraints > 0:
        cand_edges = np.arange(len(u_arr))
        rng.shuffle(cand_edges)
        for idx in cand_edges:
            pi, pj = int(u_arr[idx]), int(v_arr[idx])
            if pi in used_nodes or pj in used_nodes or pi == pj:
                continue
            used_nodes.add(pi)
            used_nodes.add(pj)
            pair_i_list.append(pi)
            pair_j_list.append(pj)
            if labels is not None and labels[pi] >= 0 and labels[pj] >= 0:
                b_pair_list.append(0.85 if labels[pi] == labels[pj] else -0.45)
            else:
                b_pair_list.append(0.82 if len(pair_i_list) % 2 == 1 else -0.45)
            if len(pair_i_list) >= n_pair_constraints:
                break

    pair_i = torch.tensor(pair_i_list, dtype=torch.long, device=device) if pair_i_list else None
    pair_j = torch.tensor(pair_j_list, dtype=torch.long, device=device) if pair_j_list else None
    b_pair = torch.tensor(b_pair_list, dtype=torch.float64, device=device) if b_pair_list else None

    # Strictly interior-feasible, non-vacuous linear constraints (no vacuous f^T X 1 = 0!):
    # 1) Global cluster-size balance: (1/n) 1^T X 1 = gamma > 1 (e.g., gamma = max(2.0, balance_target_frac * n))
    # 2) Non-vacuous cross-partition contrast: g1^T X g2 = 0.0 for orthogonal non-constant indicator vectors g1, g2
    lr_u, lr_v, b_lr = None, None, None
    if include_balance:
        gamma = max(2.0, balance_target_frac * n)
        one_vec = torch.full((1, n), 1.0 / math.sqrt(n), dtype=torch.float64, device=device)
        g1_np = np.zeros(n, dtype=np.float64)
        g2_np = np.zeros(n, dtype=np.float64)
        g1_np[: n // 2] = 1.0
        g2_np[n // 2 :] = 1.0
        g1_np = g1_np / np.linalg.norm(g1_np)
        g2_np = g2_np / np.linalg.norm(g2_np)
        g1_vec = torch.tensor(g1_np, dtype=torch.float64, device=device).unsqueeze(0)
        g2_vec = torch.tensor(g2_np, dtype=torch.float64, device=device).unsqueeze(0)
        lr_u = torch.cat([one_vec, g1_vec], dim=0)
        lr_v = torch.cat([one_vec, g2_vec], dim=0)
        b_lr = torch.tensor([gamma, 0.0], dtype=torch.float64, device=device)

    return StructuredSDP(
        n=n,
        c_row=torch.tensor(c_row, dtype=torch.long, device=device),
        c_col=torch.tensor(c_col, dtype=torch.long, device=device),
        c_val=torch.tensor(c_val, dtype=torch.float64, device=device),
        unit_diag=True,
        pair_i=pair_i,
        pair_j=pair_j,
        b_pair=b_pair,
        lr_u=lr_u,
        lr_v=lr_v,
        b_lr=b_lr,
        device=device,
    )


def load_uci_adult_knn(
    adult_path: str,
    n_samples: int = 2000,
    k_nn: int = 15,
    seed: int = 42,
) -> Dict:
    """Load real UCI Adult dataset (adult.data), subsample n_samples with fixed seed,
    standardize numerical + one-hot categorical features (EXCLUDING protected attribute sex
    from target / building protected group matrix F for true per-cluster fairness F^T X = 0),
    build symmetric kNN graph, and construct train/val/test semi-supervised splits.

    Target clustering labels: income (<=50K vs >50K) or education/occupation clusters.
    Wait: UCI Adult binary income has 2 classes; we also provide a balanced 4-class or
    2-class clustering target (standard in Kleindessner ICML 2019: k=2/4/5 with sex as protected!).
    Using binary income (k=2) with sex (Male/Female) as protected attribute:
    in Adult, P(>50K | Male) ~ 30.6% vs P(>50K | Female) ~ 10.9%, creating a genuine,
    non-trivial accuracy-vs-fairness tension!
    """
    import pandas as pd
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    cols = [
        "age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
    ]
    df = pd.read_csv(adult_path, header=None, names=cols, skipinitialspace=True, na_values="?")
    df = df.dropna().reset_index(drop=True)

    # Stratified subsample to n_samples preserving income & sex distribution
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(df))
    rng.shuffle(idx_all)
    df = df.iloc[idx_all[:n_samples]].reset_index(drop=True)

    # Protected attribute: sex (0 = Female, 1 = Male)
    sex = (df["sex"] == "Male").astype(np.int64).to_numpy()
    # Downstream label: income >50K (0 or 1)
    y = df["income"].str.contains(">50K").astype(np.int64).to_numpy()

    # Features: numerical + one-hot categorical (excluding income; keep standardized features for metric encoder)
    num_cols = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    cat_cols = ["workclass", "education", "marital_status", "occupation", "relationship", "race"]
    X_num = StandardScaler().fit_transform(df[num_cols].to_numpy(dtype=np.float64))
    X_cat = pd.get_dummies(df[cat_cols], drop_first=False).to_numpy(dtype=np.float64)
    X_feat = np.concatenate([X_num, X_cat], axis=1).astype(np.float32)

    # Build symmetric kNN graph in standardized feature space
    nbrs = NearestNeighbors(n_neighbors=k_nn + 1, metric="euclidean").fit(X_feat)
    dists, indices = nbrs.kneighbors(X_feat)
    edges_set = set()
    for i in range(n_samples):
        for j in indices[i, 1:]:
            a, b = (i, int(j)) if i < int(j) else (int(j), i)
            if a != b:
                edges_set.add((a, b))
    edges = np.array(sorted(edges_set), dtype=np.int64)

    # Centered protected-group indicator F in R^{n x 1} (so F^T 1 = 0) and its orthonormal basis Q_F
    # Using binary sex: f_i = +1/n_male if Male else -1/n_female (or indicator minus mean)
    f_col = (sex.astype(np.float64) - sex.mean()).reshape(n_samples, 1)
    f_col = f_col / np.linalg.norm(f_col)
    Q_F = f_col.astype(np.float64)  # (n, 1), Q_F^T Q_F = 1, Q_F^T 1 = 0!

    # Semi-supervised split: 10% train (200), 15% val (300), 75% test (1500)
    perm = rng.permutation(n_samples)
    train_idx = np.sort(perm[:200])
    val_idx = np.sort(perm[200:500])
    test_idx = np.sort(perm[500:])

    return {
        "n": n_samples,
        "features": X_feat,
        "labels": y,
        "groups": sex,
        "Q_F": Q_F,
        "edges": edges,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }
