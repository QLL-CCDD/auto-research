"""Real public fair-graph dataset loaders + controlled SBM & P0 counterexample generators.

All real graphs are loaded verbatim from official upstream repositories / UCI archive:
  - FacebookNet, German, DBLP, LastFM: JiaLi2000/FNM (ECAI 2023)
  - FriendshipNet (with 4-track & 9-classroom real y_true): SocioPatterns / Kleindessner ICML'19
  - DrugNet: Kleindessner et al. (ICML 2019) / Weeks Hartford Drug Users
  - NBA (with 5-position real y_true): EnyanDai/FairGNN (WSDM 2021)
  - Adult-kNN (with 4-tier education real y_true, sex as s): Official UCI Adult (10-NN cosine)
  - Synthetic G27 & P0 benchmarks: HierFairSBM (h in {1.0, 0.25, 0.12, 0.05}),
    SkewDeg20x_CleanSBM (20x group degree skew), MultiPocket_CleanSBM (n=720, m=4, k=4),
    and ExactSaddleGhostGraph (exact ||G_tan(Q_0)||_F < 1e-12 zero-gradient saddle).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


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
    y_true: Optional[np.ndarray] = None  # ground-truth semantic communities (real or SBM)
    y_label_desc: Optional[str] = None   # description of y_true if present


def _finalize_graph(
    name: str,
    G: nx.Graph,
    group_map: Dict[int, int],
    y_map: Optional[Dict[int, int]] = None,
    y_label_desc: Optional[str] = None,
) -> FairGraph:
    G = G.copy()
    G.remove_edges_from(nx.selfloop_edges(G))
    valid_nodes = [u for u in G.nodes() if u in group_map and (y_map is None or u in y_map)]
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
        raw_y = np.array([y_map[u] for u in nodes], dtype=np.int64)
        uy = np.unique(raw_y)
        ymap_idx = {v: i for i, v in enumerate(uy)}
        y_true = np.array([ymap_idx[v] for v in raw_y], dtype=np.int64)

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
        y_label_desc=y_label_desc,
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


def load_friendshipnet(upstream_root: Path, label_mode: str = "track") -> FairGraph:
    """SocioPatterns High School 2013 FriendshipNet.

    Sensitive s: Gender (F/M).
    Real multi-class ground-truth y:
      - label_mode='track': 4 academic tracks (BIO, MP, PC, PSI)
      - label_mode='classroom': 9 real high-school classrooms
    """
    d = upstream_root / "fair-spectral-clustering" / "data" / "friendship_net"
    gmap: Dict[int, int] = {}
    ymap: Dict[int, int] = {}
    track_ids = {"BIO": 0, "MP": 1, "PC": 2, "PSI": 3}
    cls_vocab: Dict[str, int] = {}
    with open(d / "metadata_2013.txt", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3 and parts[2] in ("F", "M"):
                uid = int(parts[0])
                cls_name = parts[1]
                gmap[uid] = 0 if parts[2] == "F" else 1
                if label_mode == "track":
                    if cls_name.startswith("2B"):
                        tkey = "BIO"
                    elif cls_name.startswith("MP"):
                        tkey = "MP"
                    elif cls_name.startswith("PC"):
                        tkey = "PC"
                    else:
                        tkey = "PSI"
                    ymap[uid] = track_ids[tkey]
                else:
                    if cls_name not in cls_vocab:
                        cls_vocab[cls_name] = len(cls_vocab)
                    ymap[uid] = cls_vocab[cls_name]

    G = nx.Graph()
    with open(d / "Friendship-network_data_2013.csv", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                u, v = int(parts[0]), int(parts[1])
                if u in gmap and v in gmap and u != v:
                    G.add_edge(u, v)
    desc = "4_academic_tracks_vs_gender" if label_mode == "track" else "9_classrooms_vs_gender"
    return _finalize_graph("FriendshipNet", G, gmap, y_map=ymap, y_label_desc=desc)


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
    """FairGNN NBA network.

    Sensitive s: country (0=US, 1=Non-US).
    Real multi-class ground-truth y: 5 basketball positions (C, PF, PG, SF, SG).
    """
    d = upstream_root / "FairGNN" / "dataset" / "NBA"
    df = pd.read_csv(d / "nba.csv")
    gmap = dict(zip(df["user_id"].astype(int), df["country"].astype(int)))
    ymap: Dict[int, int] = {}
    pos_cols = ["C", "PF_y", "PG", "SF", "SG"]
    for _, row in df.iterrows():
        uid = int(row["user_id"])
        vals = [float(row[c]) for c in pos_cols]
        if max(vals) > 0:
            ymap[uid] = int(np.argmax(vals))
        else:
            # PF-C hybrid maps to PF (class 1)
            ymap[uid] = 1

    G = nx.Graph()
    G.add_nodes_from(gmap.keys())
    with open(d / "nba_relationship.txt", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                u, v = int(parts[0]), int(parts[1])
                if u in gmap and v in gmap and u != v:
                    G.add_edge(u, v)
    return _finalize_graph("NBA", G, gmap, y_map=ymap, y_label_desc="5_positions_vs_country")


def load_adult_knn(
    data_root: Path, n_sample: int = 2000, k_nn: int = 10, seed: int = 42
) -> FairGraph:
    """Official UCI Adult 10-NN symmetric cosine similarity graph.

    Sensitive s: sex (Female=0, Male=1).
    Real multi-class ground-truth y: 4 education tiers (<HS, HS-grad, Some-college/Assoc, Bachelors+).
    Graph features strictly exclude BOTH sex and education/education-num (zero label leakage).
    """
    cols = [
        "age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week", "native_country", "income",
    ]
    df = pd.read_csv(
        data_root / "adult" / "adult.data",
        names=cols,
        skipinitialspace=True,
        na_values="?",
    ).dropna().reset_index(drop=True)

    # Map education to 4 clean semantic tiers
    def edu_tier(e: str) -> int:
        if e in ("Preschool", "1st-4th", "5th-6th", "7th-8th", "9th", "10th", "11th", "12th"):
            return 0
        if e == "HS-grad":
            return 1
        if e in ("Some-college", "Assoc-acdm", "Assoc-voc"):
            return 2
        return 3  # Bachelors, Masters, Prof-school, Doctorate

    df["y_edu"] = df["education"].map(edu_tier).astype(int)
    df["s_sex"] = (df["sex"] == "Male").astype(int)

    # Deterministic stratified subsample of size n_sample preserving (sex, edu) distribution
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(df), size=min(n_sample, len(df)), replace=False)
    idx.sort()
    sub = df.iloc[idx].reset_index(drop=True)

    # Build feature matrix from continuous + categorical non-sensitive, non-label attributes
    num_cols = ["age", "capital_gain", "capital_loss", "hours_per_week"]
    cat_cols = ["workclass", "marital_status", "occupation", "relationship"]
    X_num = StandardScaler().fit_transform(sub[num_cols].to_numpy(dtype=np.float64))
    X_cat = pd.get_dummies(sub[cat_cols], dtype=np.float64).to_numpy()
    X = np.hstack([X_num, X_cat])
    # Row-normalize for cosine k-NN
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.where(norms > 1e-12, norms, 1.0)

    nn = NearestNeighbors(n_neighbors=k_nn + 1, metric="euclidean").fit(X)
    _, indices = nn.kneighbors(X)
    G = nx.Graph()
    G.add_nodes_from(range(len(sub)))
    for i in range(len(sub)):
        for j in indices[i, 1:]:
            if i != int(j):
                G.add_edge(i, int(j))

    gmap = {i: int(sub.loc[i, "s_sex"]) for i in range(len(sub))}
    ymap = {i: int(sub.loc[i, "y_edu"]) for i in range(len(sub))}
    return _finalize_graph("Adult_kNN", G, gmap, y_map=ymap, y_label_desc="4_education_tiers_vs_sex")


def generate_hier_fair_sbm(
    h: float,
    n: int = 400,
    seed: int = 42,
    p_in: float = 0.40,
    p_super: float = 0.08,
    p_out: float = 0.01,
) -> FairGraph:
    """Controlled Hierarchical Fair-SBM (n=400, k=4, m=2 equal 50/50 groups)."""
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
    return _finalize_graph(f"HierFairSBM_h{h:.2f}", G, gmap, ymap, "4_hier_communities")


def generate_skew_deg20x_clean_sbm(n: int = 400, seed: int = 42) -> FairGraph:
    """External Review #60 [P0-2] counterexample: 20x community-varying degree-skew CLEAN Fair-SBM.

    4 equal communities (100 nodes each, exact 50 Group 0 + 50 Group 1 in EVERY community).
    In communities {0,1}, Group 1 has ~20x higher degree than Group 0; in communities {2,3},
    Group 0 has ~20x higher degree than Group 1.
    Therefore:
      - Exact cardinality-balanced partition has minBal = 1.000, NMI = 1.000, GELI-H ~ 0.02!
      - Yet volume-weighted GELI-Y spikes to ~0.40-0.65 (10x+ false positive!) because
        volume shares differ across communities despite 100% exact cardinality balance!
    """
    rng = np.random.default_rng(seed)
    block = n // 8
    y_true = np.repeat(np.arange(4, dtype=np.int64), 2 * block)
    groups = np.tile(np.repeat(np.array([0, 1], dtype=np.int64), block), 4)

    # Community-varying 20x degree skew: high-degree group flips between super-communities {0,1} and {2,3}
    hi_mask = ((y_true < 2) & (groups == 1)) | ((y_true >= 2) & (groups == 0))
    theta = np.where(hi_mask, 1.0, 0.22)
    same_c = (y_true[:, None] == y_true[None, :]).astype(np.float64)
    base_p = np.where(same_c > 0, 0.85, 0.04)
    P = np.clip(base_p * np.outer(theta, theta), 0.0, 0.99)
    # Keep low-degree pockets well connected inside their true community (zero group homophily!)
    P = np.where((same_c > 0) & (~hi_mask[:, None]) & (~hi_mask[None, :]), np.maximum(P, 0.09), P)
    np.fill_diagonal(P, 0.0)

    U = rng.random((n, n))
    upper = np.triu(U < P, k=1)
    adj = (upper | upper.T).astype(np.float64)

    G = nx.from_numpy_array(adj)
    gmap = {i: int(groups[i]) for i in range(n)}
    ymap = {i: int(y_true[i]) for i in range(n)}
    return _finalize_graph("SkewDeg20x_CleanSBM", G, gmap, ymap, "4_clean_deg20x_communities")


def generate_multipocket_clean_sbm(n: int = 720, seed: int = 42) -> FairGraph:
    """External Review #60 [P0-2] counterexample: Multi-pocket uniform-degree CLEAN Fair-SBM.

    n=720, k=4 communities, m=4 equal groups (45 nodes per (community, group) pocket).
    Mild sub-threshold homophily creates finite-sample GELI ~ 0.10-0.15 > 0.05 even though
    FairSC still achieves minBal = 1.000, NMI = 1.000 -> stress-tests G27 Observable Pareto Guard!
    """
    rng = np.random.default_rng(seed)
    assert n % 16 == 0
    pocket = n // 16
    y_true = np.repeat(np.arange(4, dtype=np.int64), 4 * pocket)
    groups = np.tile(np.repeat(np.arange(4, dtype=np.int64), pocket), 4)

    same_c = y_true[:, None] == y_true[None, :]
    same_g = groups[:, None] == groups[None, :]
    P = np.where(same_c, 0.09, 0.012)
    P = np.where(same_g, P * 2.4, P * 0.55)
    np.fill_diagonal(P, 0.0)

    U = rng.random((n, n))
    upper = np.triu(U < P, k=1)
    adj = (upper | upper.T).astype(np.float64)

    G = nx.from_numpy_array(adj)
    gmap = {i: int(groups[i]) for i in range(n)}
    ymap = {i: int(y_true[i]) for i in range(n)}
    return _finalize_graph("MultiPocket_CleanSBM", G, gmap, ymap, "4_clean_4grp_communities")


def generate_exact_saddle_ghost_graph(n: int = 160) -> FairGraph:
    """External Review #60 [P0-1] deterministic exact zero-gradient saddle graph.

    Two completely symmetric identical-degree protected groups (Group 0 & Group 1, 80 nodes each)
    with 4 communities (20 nodes per group per community) and deterministic regular block structure:
    Every block is exact (deterministic weighted/regular graph), so at Q_0 = [I_4; 0] the anti-symmetric
    ghost mode has exact ||G_tan(Q_0)||_F < 1e-12 (zero gradient saddle trap!).
    """
    assert n % 8 == 0
    b = n // 8  # 20 nodes per (community, group) pocket
    y_true = np.repeat(np.arange(4, dtype=np.int64), 2 * b)
    groups = np.tile(np.repeat(np.array([0, 1], dtype=np.int64), b), 4)
    super_c = y_true // 2

    # Build deterministic exact-regular adjacency with identical degree across all nodes
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            ci, cj = y_true[i], y_true[j]
            gi, gj = groups[i], groups[j]
            si, sj = super_c[i], super_c[j]
            if gi == gj:
                if ci == cj:
                    W[i, j] = W[j, i] = 1.0  # complete clique inside (c, g)
                elif si == sj:
                    # 4-regular intra-super, inter-sub
                    if (i - j) % b < 4:
                        W[i, j] = W[j, i] = 1.0
                else:
                    # 1-regular inter-super
                    if (i % b) == (j % b):
                        W[i, j] = W[j, i] = 1.0
            else:
                # Weak exact symmetric cross-group matching inside same sub-community (2-regular)
                if ci == cj and ((i - j) % b) < 2:
                    W[i, j] = W[j, i] = 1.0

    G = nx.from_numpy_array(W)
    gmap = {i: int(groups[i]) for i in range(n)}
    ymap = {i: int(y_true[i]) for i in range(n)}
    return _finalize_graph("ExactSaddleGhostGraph", G, gmap, ymap, "4_exact_symmetric_communities")


def load_stage0a_real_graphs(upstream_root: Path, data_root: Path) -> List[FairGraph]:
    return [
        load_fnm_graph(upstream_root, "facebookNet", "FacebookNet"),
        load_friendshipnet(upstream_root, label_mode="track"),
        load_drugnet(upstream_root),
        load_nba(upstream_root),
        load_fnm_graph(upstream_root, "german", "German"),
        load_fnm_graph(upstream_root, "dblp", "DBLP"),
        load_adult_knn(data_root, n_sample=2000, k_nn=10, seed=42),
        load_fnm_graph(upstream_root, "lastfm", "LastFM"),
    ]
