"""Real public fair-graph dataset loaders + controlled Hierarchical Fair-SBM.

All real graphs are loaded verbatim from official upstream repositories cloned
under UPSTREAM_ROOT:
  - FacebookNet, German, DBLP, LastFM: JiaLi2000/FNM (ECAI 2023)
  - FriendshipNet, DrugNet: Kleindessner et al. (ICML 2019) / fair-spectral-clustering
  - NBA: EnyanDai/FairGNN (WSDM 2021)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class FairGraph:
    name: str
    W: sp.csr_matrix            # symmetric binary adjacency, zero diagonal, LCC
    groups: np.ndarray          # int64 in {0, ..., m-1}
    n: int
    m: int
    num_edges: int
    homophily: float
    group_counts: List[int]
    y_true: Optional[np.ndarray] = None  # ground-truth communities (SBM only)


def _finalize_graph(
    name: str,
    G: nx.Graph,
    group_map: Dict[int, int],
    y_map: Optional[Dict[int, int]] = None,
) -> FairGraph:
    G = G.copy()
    G.remove_edges_from(nx.selfloop_edges(G))
    valid_nodes = [u for u in G.nodes() if u in group_map]
    G = G.subgraph(valid_nodes).copy()
    lcc = max(nx.connected_components(G), key=len)
    nodes = sorted(lcc)
    sub = G.subgraph(nodes)

    W = sp.csr_matrix(
        nx.to_scipy_sparse_array(sub, nodelist=nodes, dtype=np.float64, format="csr")
    )
    W.data[:] = 1.0
    W.setdiag(0.0)
    W.eliminate_zeros()
    W = ((W + W.T) > 0).astype(np.float64).tocsr()

    raw_g = np.array([group_map[u] for u in nodes], dtype=np.int64)
    uniq = np.unique(raw_g)
    remap = {v: i for i, v in enumerate(uniq)}
    groups = np.array([remap[v] for v in raw_g], dtype=np.int64)
    m = len(uniq)
    counts = [int(np.sum(groups == s)) for s in range(m)]

    rows, cols = W.nonzero()
    upper = rows < cols
    num_edges = int(np.sum(upper))
    same = int(np.sum(groups[rows[upper]] == groups[cols[upper]]))
    hom = same / max(1, num_edges)

    y_true = None
    if y_map is not None:
        y_true = np.array([y_map[u] for u in nodes], dtype=np.int64)

    return FairGraph(
        name=name,
        W=W,
        groups=groups,
        n=len(nodes),
        m=m,
        num_edges=num_edges,
        homophily=float(hom),
        group_counts=counts,
        y_true=y_true,
    )


def load_fnm_graph(upstream_root: Path, name: str, display_name: str) -> FairGraph:
    d = upstream_root / "FNM" / "datasets" / "processed" / name
    e = pd.read_csv(d / f"{name}_edges.csv")
    c = pd.read_csv(d / f"{name}_colors.csv", header=None)
    G = nx.Graph()
    G.add_nodes_from(c[0].astype(int).tolist())
    G.add_edges_from(zip(e.iloc[:, 0].astype(int), e.iloc[:, 1].astype(int)))
    gmap = dict(zip(c[0].astype(int), c[1].astype(int)))
    return _finalize_graph(display_name, G, gmap)


def load_friendshipnet(upstream_root: Path) -> FairGraph:
    d = upstream_root / "fair-spectral-clustering" / "data" / "friendship_net"
    gmap: Dict[int, int] = {}
    with open(d / "metadata_2013.txt", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3 and parts[2] in ("F", "M"):
                gmap[int(parts[0])] = 0 if parts[2] == "F" else 1
    G = nx.Graph()
    with open(d / "Friendship-network_data_2013.csv", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                u, v = int(parts[0]), int(parts[1])
                if u in gmap and v in gmap and u != v:
                    G.add_edge(u, v)
    return _finalize_graph("FriendshipNet", G, gmap)


def load_drugnet(upstream_root: Path) -> FairGraph:
    d = upstream_root / "fair-spectral-clustering" / "data" / "drug"
    node_ids: List[int] = []
    rows: List[np.ndarray] = []
    with open(d / "DRUGNET.csv", "r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            vals = [int(x) for x in line.strip().split(",")]
            node_ids.append(vals[0])
            rows.append(np.array(vals[1:], dtype=np.int32))
    adj = np.vstack(rows)
    adj_sym = ((adj + adj.T) > 0).astype(np.int32)
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}

    gmap: Dict[int, int] = {}
    with open(d / "DRUGATTR.csv", "r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            vals = [int(x) for x in line.strip().split(",")[:3]]
            nid, eth = vals[0], vals[1]
            if nid in id_to_idx:
                idx = id_to_idx[nid]
                # Standard Kleindessner ICML'19 3-group ethnicity partition
                if eth == 2:
                    gmap[idx] = 0
                elif eth == 3:
                    gmap[idx] = 1
                else:
                    gmap[idx] = 2

    G = nx.Graph()
    G.add_nodes_from(range(len(node_ids)))
    ii, jj = np.where(np.triu(adj_sym, k=1) > 0)
    G.add_edges_from(zip(ii.tolist(), jj.tolist()))
    return _finalize_graph("DrugNet", G, gmap)


def load_nba(upstream_root: Path) -> FairGraph:
    d = upstream_root / "FairGNN" / "dataset" / "NBA"
    df = pd.read_csv(d / "nba.csv")
    gmap = dict(zip(df["user_id"].astype(int), df["country"].astype(int)))
    G = nx.Graph()
    G.add_nodes_from(gmap.keys())
    with open(d / "nba_relationship.txt", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                u, v = int(parts[0]), int(parts[1])
                if u in gmap and v in gmap and u != v:
                    G.add_edge(u, v)
    return _finalize_graph("NBA", G, gmap)


def generate_hier_fair_sbm(
    h: float,
    n: int = 400,
    seed: int = 42,
    p_in: float = 0.40,
    p_super: float = 0.08,
    p_out: float = 0.01,
) -> FairGraph:
    """Controlled Hierarchical Fair-SBM (n=400, k=4, m=2 equal 50/50 groups).

    - 4 ground-truth communities C0, C1, C2, C3 (100 nodes each: 50 group 0, 50 group 1).
    - 2 super-communities {C0, C1} and {C2, C3}.
    - Cross-group edge probability scaled by homophily factor h in (0, 1].
      At h = 1.0 (clean Fair-SBM), groups are statistically indistinguishable (GELI ~ 0).
      At h <= 0.15, lambda_1^intra + Delta_cross < lambda_fair_sub, triggering exact
      anti-symmetric ghost-mode invasion (u^(A) +/- u^(B)) inside ker(F^T).
    """
    rng = np.random.default_rng(seed)
    assert n % 8 == 0
    block = n // 8
    y_true = np.repeat(np.arange(4, dtype=np.int64), 2 * block)
    groups = np.tile(np.repeat(np.array([0, 1], dtype=np.int64), block), 4)
    super_c = y_true // 2

    P = np.full((n, n), p_out, dtype=np.float64)
    same_super = super_c[:, None] == super_c[None, :]
    same_sub = y_true[:, None] == y_true[None, :]
    same_grp = groups[:, None] == groups[None, :]

    P[same_super] = p_super
    P[same_sub] = p_in
    P[~same_grp] *= h
    np.fill_diagonal(P, 0.0)

    U = rng.random((n, n))
    upper = np.triu(U < P, k=1)
    adj = (upper | upper.T).astype(np.float64)

    G = nx.from_numpy_array(adj)
    gmap = {i: int(groups[i]) for i in range(n)}
    ymap = {i: int(y_true[i]) for i in range(n)}
    return _finalize_graph(f"HierFairSBM_h{h:.2f}", G, gmap, ymap)


def load_stage0_real_graphs(upstream_root: Path) -> List[FairGraph]:
    return [
        load_fnm_graph(upstream_root, "facebookNet", "FacebookNet"),
        load_friendshipnet(upstream_root),
        load_drugnet(upstream_root),
        load_nba(upstream_root),
        load_fnm_graph(upstream_root, "german", "German"),
        load_fnm_graph(upstream_root, "dblp", "DBLP"),
        load_fnm_graph(upstream_root, "lastfm", "LastFM"),
    ]
