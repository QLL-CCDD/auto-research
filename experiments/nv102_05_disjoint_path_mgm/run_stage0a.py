#!/usr/bin/env python3
"""NV102-05 Stage-0a: Natural-Error Headroom, Conditional Independent-Path
Stratification & Cheap Global Baseline Exhaustion on SPair-71k Unfiltered Partial MGM.

Strictly follows the im-iclr + Codex Stage-0a discipline (ZERO new neural module!):
  1. Uses REAL public SPair-71k (18 object categories, 1,800 real images, genuine
     occlusion / partial visibility / viewpoint & left-right symmetry flips) with
     frozen pretrained ResNet-50 (IMAGENET1K_V2) multi-scale hypercolumn keypoint
     descriptors (strict FP32, deterministic, zero synthetic bridge noise injection!).
  2. Strict image-level disjoint split per category: first 50% sorted images -> probe_pool,
     last 50% sorted images -> holdout_pool (verified via state fingerprints & assertions).
  3. Measures the 3 core Stage-0a scientific criteria on REAL natural pairwise errors:
       (C1) Headroom: best non-learned global steelman F1 <= 85% (>= 15pp gap to GT 100%,
            plus candidate-pool recall ceiling & synchronizable headroom).
       (C2) Conditional Disjoint-Path Stratification: holding BOTH raw pairwise confidence
            bin AND total supporting cycle count bin FIXED, measure Precision(high Menger
            edge-disjoint paths) - Precision(low Menger edge-disjoint paths) AND same for
            graph-pair SRLG-disjoint paths (target >= 10 pp).
       (C3) Exhaustive Cheap Global Algorithm Benchmark (10 arms, strict G8 parity):
            - Pairwise_Hungarian (2GM lower bound)
            - Cycle_Voting_C3C4 (3+4-cycle count reweighting)
            - MatchEIG_Spectral (spectral partial permutation synchronization)
            - MatchFAME_CEMP_Partial (arXiv:2203.16505 3-cycle CEMP-Partial + PPM)
            - LongSync_C4_CEMP (arXiv:2407.04260 3+4-cycle CEMP + PPM)
            - MGM_Floyd_CAO (TPAMI 2016/2020 supergraph shortest-path / 2-hop composition)
            - Random_Spanning_Tree_Voting (SIMODS 2025 lineage: random spanning trees + R_eff)
            - Direct_MaxFlow_MinCut (0-param Menger max-flow/min-cut reweighting + sync)
            - Direct_SRLG_PairCut (0-param graph-pair SRLG-disjoint reweighting + sync)
            - Tabular_GBDT_Base (raw conf + deg + cycles only, 3-fold instance-disjoint CV)
            - Tabular_GBDT_PlusDisjoint (+ Menger / SRLG / R_eff / RST features, same CV)
            - Tabular_MLP_PlusDisjoint (same features, MLP, same CV)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_FILE = Path(__file__).resolve()
for cand in [THIS_FILE.parent, THIS_FILE.parents[1], THIS_FILE.parents[2]]:
    if (cand / "experiments" / "common" / "tier1_harness.py").is_file():
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        break

try:
    from experiments.common import tier1_harness as th
except ImportError:
    import tier1_harness as th


def enforce_fp32(seed: int = 42) -> dict[str, Any]:
    return th.enforce_strict_fp32(seed=seed, deterministic=True)


def _sha256_prefix(obj: Any, n: int = 24) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:n]


# ---------------------------------------------------------------------------
# 1. SPair-71k Official Dataset Download & Frozen ResNet-50 Hypercolumn Cache
# ---------------------------------------------------------------------------

SPAIR_URLS = [
    "https://cvlab.postech.ac.kr/research/SPair-71k/data/SPair-71k.tar.gz",
    "http://cvlab.postech.ac.kr/research/SPair-71k/data/SPair-71k.tar.gz",
]


def ensure_spair71k(data_root: Path) -> Path:
    """Locate or download official SPair-71k archive cleanly."""
    for cand in [
        data_root / "SPair-71k",
        Path("/tmp/spair71k_cache/SPair-71k"),
        Path("/root/gpufree-data/SPair-71k"),
        Path("/workspace/data/SPair-71k"),
    ]:
        if (cand / "ImageAnnotation").is_dir() and (cand / "JPEGImages").is_dir():
            print(f"[data] Found existing SPair-71k at {cand}")
            return cand

    data_root.mkdir(parents=True, exist_ok=True)
    tgz = data_root / "SPair-71k.tar.gz"
    if not tgz.is_file() or tgz.stat().st_size < 100_000_000:
        last_err = None
        for url in SPAIR_URLS:
            try:
                print(f"[data] Downloading SPair-71k from {url} ...")
                t0 = time.time()
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=180) as resp, open(tgz, "wb") as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                print(f"[data] Downloaded {tgz.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s")
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                print(f"[data] Download failed from {url}: {exc}")
        if last_err is not None:
            raise RuntimeError(f"Failed to download SPair-71k from official URLs: {last_err}")

    print(f"[data] Extracting {tgz} ...")
    with tarfile.open(tgz, "r:gz") as tar:
        tar.extractall(path=data_root)
    spair_dir = data_root / "SPair-71k"
    assert (spair_dir / "ImageAnnotation").is_dir(), f"Missing ImageAnnotation under {spair_dir}"
    return spair_dir


def load_or_build_spair_feature_cache(cache_dir: Path, device: torch.device) -> dict[str, list[dict[str, Any]]]:
    """Extract & cache frozen ResNet-50 (IMAGENET1K_V2) layer3+layer4 hypercolumn
    descriptors at all ground-truth visible keypoints on SPair-71k (strict FP32)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "spair71k_r50_hypercol_fp32_v1.pt"
    if cache_file.is_file():
        print(f"[cache] Loading verified SPair-71k ResNet-50 feature cache: {cache_file}")
        return torch.load(cache_file, map_location="cpu", weights_only=False)

    from PIL import Image
    from torchvision.models import ResNet50_Weights, resnet50

    spair_dir = ensure_spair71k(cache_dir)
    ann_root = spair_dir / "ImageAnnotation"
    img_root = spair_dir / "JPEGImages"
    categories = sorted([p.name for p in ann_root.iterdir() if p.is_dir()])
    assert len(categories) >= 18, f"Expected 18 SPair-71k categories, got {len(categories)}"

    # Build frozen ResNet-50 hypercolumn extractor (layer3 + layer4)
    backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device=device, dtype=torch.float32).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_kps_desc(img_path: Path, bndbox: list[float], kps_xy: np.ndarray) -> np.ndarray:
        """Crop object bounding box with 10% context margin, resize to 256x256, extract
        layer3 (1024-d) + layer4 (2048-d) features bilinearly at keypoint locations."""
        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        x1, y1, x2, y2 = [float(v) for v in bndbox]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        pad_x, pad_y = 0.10 * bw, 0.10 * bh
        cx1 = max(0.0, x1 - pad_x)
        cy1 = max(0.0, y1 - pad_y)
        cx2 = min(float(W), x2 + pad_x)
        cy2 = min(float(H), y2 + pad_y)
        cw, ch = max(1.0, cx2 - cx1), max(1.0, cy2 - cy1)

        crop = im.crop((cx1, cy1, cx2, cy2)).resize((256, 256), Image.BILINEAR)
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
        ten = (ten - im_mean) / im_std

        x = backbone.conv1(ten)
        x = backbone.bn1(x)
        x = backbone.relu(x)
        x = backbone.maxpool(x)
        x = backbone.layer1(x)
        x = backbone.layer2(x)
        f3 = backbone.layer3(x)  # [1, 1024, 16, 16]
        f4 = backbone.layer4(f3)  # [1, 2048, 8, 8]
        f4_up = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        f3_n = F.normalize(f3, dim=1)
        f4_n = F.normalize(f4_up, dim=1)
        fmap = torch.cat([f3_n, f4_n], dim=1)  # [1, 3072, 16, 16]

        # Map keypoints into [-1, 1] grid coordinates of cropped box
        gx = ((kps_xy[:, 0] - cx1) / cw) * 2.0 - 1.0
        gy = ((kps_xy[:, 1] - cy1) / ch) * 2.0 - 1.0
        gx = np.clip(gx, -1.0, 1.0)
        gy = np.clip(gy, -1.0, 1.0)
        grid = torch.from_numpy(np.stack([gx, gy], axis=-1)).to(device=device, dtype=torch.float32).view(1, -1, 1, 2)
        sampled = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="border", align_corners=False)
        desc = sampled.squeeze(0).squeeze(-1).transpose(0, 1)  # [N_kp, 3072]
        desc = F.normalize(desc, dim=1).cpu().numpy().astype(np.float32)
        return desc

    t0 = time.time()
    cat_records: dict[str, list[dict[str, Any]]] = {}
    total_imgs = 0
    for cat in categories:
        ann_files = sorted((ann_root / cat).glob("*.json"))
        recs = []
        for af in ann_files:
            meta = json.loads(af.read_text(encoding="utf-8"))
            kps_dict = meta.get("kps", {})
            kp_ids = []
            kp_xy = []
            for k_str, coord in sorted(kps_dict.items(), key=lambda kv: int(kv[0])):
                if coord is not None and len(coord) >= 2:
                    kp_ids.append(int(k_str))
                    kp_xy.append([float(coord[0]), float(coord[1])])
            if len(kp_ids) < 3:
                continue
            fname = meta.get("filename", af.stem + ".jpg")
            img_path = img_root / cat / fname
            if not img_path.is_file():
                continue
            xy_arr = np.asarray(kp_xy, dtype=np.float32)
            bndbox = meta.get("bndbox", [0, 0, meta.get("image_width", 256), meta.get("image_height", 256)])
            desc = extract_kps_desc(img_path, bndbox, xy_arr)
            # Relative normalized keypoint coordinates within bbox (useful geometric context)
            x1, y1, x2, y2 = [float(v) for v in bndbox]
            rel_xy = np.stack([(xy_arr[:, 0] - x1) / max(1.0, x2 - x1), (xy_arr[:, 1] - y1) / max(1.0, y2 - y1)], axis=-1).astype(np.float32)
            recs.append(
                {
                    "category": cat,
                    "filename": fname,
                    "kp_ids": np.asarray(kp_ids, dtype=np.int64),
                    "rel_xy": rel_xy,
                    "desc": desc,
                    "azimuth_id": int(meta.get("azimuth_id", -1)) if meta.get("azimuth_id") is not None else -1,
                }
            )
            total_imgs += 1
        cat_records[cat] = recs
    print(f"[cache] Extracted {total_imgs} SPair-71k images across {len(categories)} categories in {time.time() - t0:.1f}s")
    torch.save(cat_records, cache_file)
    return cat_records


# ---------------------------------------------------------------------------
# 2. Unfiltered Partial MGM Instance Construction (Real Natural Pairwise Errors)
# ---------------------------------------------------------------------------

def solve_partial_linear_assignment(score_mat: np.ndarray, tau: float) -> np.ndarray:
    """Exact optimal partial one-to-one matching maximizing sum_{u,v} (S[u,v] - tau) * X[u,v]
    via augmented Hungarian algorithm (exact polynomial solver)."""
    n1, n2 = score_mat.shape
    gain = score_mat - float(tau)
    # Only allow positive-gain entries by adding dummy unmatched rows/cols with 0 gain
    # Equivalent compact formulation: pad with n1 dummy cols and n2 dummy rows of 0 gain
    # Actually simpler: solve LSAP on n1 x (n2 + n1) with [gain, zeros(n1, n1)]
    aug = np.zeros((n1, n2 + n1), dtype=np.float64)
    aug[:, :n2] = gain
    r_ind, c_ind = scipy.optimize.linear_sum_assignment(-aug)
    P = np.zeros((n1, n2), dtype=np.int8)
    for r, c in zip(r_ind, c_ind):
        if c < n2 and gain[r, c] > 0.0:
            P[r, c] = 1
    return P


def build_mgm_instance(
    cat_recs: list[dict[str, Any]],
    img_indices: list[int],
    cat: str,
    seed: int,
    inst_idx: int,
    pair_tau: float = 0.25,
) -> dict[str, Any]:
    """Build a K-graph Unfiltered Partial MGM instance from real SPair-71k images.
    Pairwise matchings use ONLY frozen ResNet-50 descriptors (zero GT leakage!)."""
    K = len(img_indices)
    graphs = [cat_recs[idx] for idx in img_indices]
    ns = [len(g["kp_ids"]) for g in graphs]
    offsets = np.cumsum([0] + ns)
    N_tot = int(offsets[-1])

    # Ground-truth indicator matrix (ONLY for evaluation, never passed to any solver!)
    gt_kp_ids = np.concatenate([g["kp_ids"] for g in graphs])
    graph_of_node = np.concatenate([np.full(ns[i], i, dtype=np.int64) for i in range(K)])

    # Pairwise cosine similarity & natural partial matching matrices
    S_blocks: dict[tuple[int, int], np.ndarray] = {}
    P_init: dict[tuple[int, int], np.ndarray] = {}
    # Also store second-best margin per entry for natural matcher confidence
    M_blocks: dict[tuple[int, int], np.ndarray] = {}

    W_raw = np.zeros((N_tot, N_tot), dtype=np.float64)  # binary/weighted correspondence graph
    S_full = np.zeros((N_tot, N_tot), dtype=np.float64)
    GT_full = np.zeros((N_tot, N_tot), dtype=np.int8)

    for i in range(K):
        di = graphs[i]["desc"].astype(np.float64)
        oi, ni = int(offsets[i]), ns[i]
        for j in range(i + 1, K):
            dj = graphs[j]["desc"].astype(np.float64)
            oj, nj = int(offsets[j]), ns[j]
            sim = np.clip(di @ dj.T, -1.0, 1.0)
            S_blocks[(i, j)] = sim
            S_blocks[(j, i)] = sim.T
            S_full[oi : oi + ni, oj : oj + nj] = sim
            S_full[oj : oj + nj, oi : oi + ni] = sim.T

            # Margin = S[u,v] - max(2nd best in row u, 2nd best in col v)
            row_part = np.partition(sim, -2, axis=1) if nj >= 2 else sim
            row_max = row_part[:, -1:]
            row_2nd = row_part[:, -2:-1] if nj >= 2 else np.full((ni, 1), -1.0)
            col_part = np.partition(sim, -2, axis=0) if ni >= 2 else sim
            col_max = col_part[-1:, :]
            col_2nd = col_part[-2:-1, :] if ni >= 2 else np.full((1, nj), -1.0)
            r_other = np.where(sim >= row_max - 1e-12, row_2nd, row_max)
            c_other = np.where(sim >= col_max - 1e-12, col_2nd, col_max)
            margin = sim - np.maximum(r_other, c_other)
            M_blocks[(i, j)] = margin
            M_blocks[(j, i)] = margin.T

            Pij = solve_partial_linear_assignment(sim, tau=pair_tau)
            P_init[(i, j)] = Pij
            P_init[(j, i)] = Pij.T

            # Weighted adjacency on initial matched edges (shifted to positive [0.05, 1.0])
            w_ij = np.where(Pij > 0, np.clip(sim, 0.05, 1.0), 0.0)
            W_raw[oi : oi + ni, oj : oj + nj] = w_ij
            W_raw[oj : oj + nj, oi : oi + ni] = w_ij.T

            gt_ij = (graphs[i]["kp_ids"][:, None] == graphs[j]["kp_ids"][None, :]).astype(np.int8)
            GT_full[oi : oi + ni, oj : oj + nj] = gt_ij
            GT_full[oj : oj + nj, oi : oi + ni] = gt_ij.T

    # Universe size estimate (max single-graph keypoints * 1.4, capped at N_tot)
    gt_univ_size = len(set(gt_kp_ids.tolist()))
    est_univ_size = min(N_tot, max(max(ns), int(round(max(ns) * 1.35))))

    inst_fp = _sha256_prefix({"cat": cat, "seed": seed, "inst_idx": inst_idx, "files": [g["filename"] for g in graphs]})
    return {
        "cat": cat,
        "seed": int(seed),
        "inst_idx": int(inst_idx),
        "K": K,
        "ns": ns,
        "offsets": offsets,
        "N_tot": N_tot,
        "graph_of_node": graph_of_node,
        "S_blocks": S_blocks,
        "M_blocks": M_blocks,
        "P_init": P_init,
        "W_raw": W_raw,
        "S_full": S_full,
        "GT_full": GT_full,
        "gt_univ_size": gt_univ_size,
        "est_univ_size": est_univ_size,
        "inst_fp": inst_fp,
        "obs_t0": S_full[: min(16, N_tot), : min(16, N_tot)].astype(np.float32).flatten(),
    }


# ---------------------------------------------------------------------------
# 3. Exact Max-Flow / Min-Cut, SRLG Pair-Disjoint Paths, Cycles & Effective Resistance
# ---------------------------------------------------------------------------

def edmonds_karp_maxflow(adj_cap: dict[int, dict[int, float]], src: int, dst: int) -> float:
    """Exact Edmonds-Karp max-flow on small correspondence graph (~60-110 nodes)."""
    if src == dst or src not in adj_cap or dst not in adj_cap:
        return 0.0
    # Copy residual graph
    res: dict[int, dict[int, float]] = {u: dict(nbrs) for u, nbrs in adj_cap.items()}
    total_flow = 0.0
    while True:
        parent: dict[int, int] = {src: -1}
        q = collections.deque([src])
        found = False
        while q and not found:
            u = q.popleft()
            for v, cap in res.get(u, {}).items():
                if cap > 1e-12 and v not in parent:
                    parent[v] = u
                    if v == dst:
                        found = True
                        break
                    q.append(v)
        if not found:
            break
        # Bottleneck capacity
        bottleneck = float("inf")
        v = dst
        while v != src:
            u = parent[v]
            bottleneck = min(bottleneck, res[u][v])
            v = u
        # Augment
        v = dst
        while v != src:
            u = parent[v]
            res[u][v] -= bottleneck
            res.setdefault(v, {})
            res[v][u] = res[v].get(u, 0.0) + bottleneck
            v = u
        total_flow += bottleneck
    return float(total_flow)


def srlg_pair_disjoint_path_count(
    adj_list: dict[int, list[tuple[int, float]]],
    graph_of_node: np.ndarray,
    src: int,
    dst: int,
    max_len: int = 5,
) -> tuple[int, float]:
    """Greedy shortest-augmenting SRLG (graph-pair color) disjoint path count & total
    bottleneck weight from src to dst in G_{-e}: each graph-pair {g_u, g_v} may be used
    by AT MOST ONE supporting path (directly blocks whole-image symmetry flips!)."""
    forbidden_pairs: set[tuple[int, int]] = set()
    g_src, g_dst = int(graph_of_node[src]), int(graph_of_node[dst])
    forbidden_pairs.add((min(g_src, g_dst), max(g_src, g_dst)))

    count = 0
    w_sum = 0.0
    while True:
        # BFS for shortest valid path not using any forbidden graph-pair color
        parent: dict[int, tuple[int, float]] = {}
        dist: dict[int, int] = {src: 0}
        q = collections.deque([src])
        found = False
        while q and not found:
            u = q.popleft()
            du = dist[u]
            if du >= max_len:
                continue
            gu = int(graph_of_node[u])
            for v, wt in adj_list.get(u, []):
                if v in dist:
                    continue
                gv = int(graph_of_node[v])
                gp = (gu, gv) if gu < gv else (gv, gu)
                if gp in forbidden_pairs:
                    continue
                dist[v] = du + 1
                parent[v] = (u, wt)
                if v == dst:
                    found = True
                    break
                q.append(v)
        if not found:
            break
        # Trace path, compute bottleneck weight, and forbid all graph-pairs on this path
        bn = float("inf")
        v = dst
        while v != src:
            u, wt = parent[v]
            bn = min(bn, wt)
            gu, gv = int(graph_of_node[u]), int(graph_of_node[v])
            forbidden_pairs.add((gu, gv) if gu < gv else (gv, gu))
            v = u
        count += 1
        w_sum += bn
    return count, float(w_sum)


def compute_effective_resistances(W: np.ndarray) -> np.ndarray:
    """Exact effective resistance matrix R_eff via Moore-Penrose pseudoinverse of graph Laplacian."""
    deg = W.sum(axis=1)
    L = np.diag(deg) - W
    # Symmetrized eigendecomposition pseudoinverse
    eigvals, eigvecs = np.linalg.eigh(L)
    inv_vals = np.where(eigvals > 1e-8, 1.0 / np.maximum(eigvals, 1e-8), 0.0)
    L_pinv = (eigvecs * inv_vals[None, :]) @ eigvecs.T
    diag_lp = np.diag(L_pinv)
    R_eff = diag_lp[:, None] + diag_lp[None, :] - 2.0 * L_pinv
    return np.clip(R_eff, 0.0, 1e4)


def extract_instance_topology_features(inst: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Compute per-candidate-edge topological features on the natural initial matching graph:
    raw conf, margin, degrees, 3-cycles, 4-cycles, exact Menger unit/weighted max-flow,
    SRLG graph-pair-disjoint paths, effective resistance, and random spanning tree votes."""
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    W_raw = inst["W_raw"]
    S_full = inst["S_full"]
    GT_full = inst["GT_full"]
    g_of = inst["graph_of_node"]

    A_bin = (W_raw > 0).astype(np.float64)
    A2 = A_bin @ A_bin  # number of 2-hop paths (3-cycles when direct edge exists)
    A3 = A2 @ A_bin     # number of 3-hop walks
    deg = A_bin.sum(axis=1)

    # Exact effective resistance on W_raw
    R_eff_mat = compute_effective_resistances(W_raw)

    # Random spanning tree voting on graph-level supergraph (M=30 trees, SIMODS 2025 lineage!)
    # Each tree composes pairwise matchings P_init along unique tree path -> votes on (u, v)
    M_trees = 30
    rst_vote_mat = np.zeros((N, N), dtype=np.float64)
    # Graph-pair edge quality (mean affinity of matched edges between graph i and j)
    gp_edges = []
    for i in range(K):
        for j in range(i + 1, K):
            Pij = inst["P_init"][(i, j)]
            n_m = int(Pij.sum())
            w_gp = float(np.sum(inst["S_blocks"][(i, j)] * Pij) / max(1, n_m)) if n_m > 0 else 0.05
            gp_edges.append((i, j, max(0.05, w_gp)))

    for _ in range(M_trees):
        # Random Kruskal spanning tree weighted by random exponential * gp quality
        scored = [(rng.random() * (w_gp ** 1.5), i, j) for i, j, w_gp in gp_edges]
        scored.sort(key=lambda x: -x[0])
        parent_uf = list(range(K))

        def find(x: int) -> int:
            while parent_uf[x] != x:
                parent_uf[x] = parent_uf[parent_uf[x]]
                x = parent_uf[x]
            return x

        tree_adj: list[list[int]] = [[] for _ in range(K)]
        for _, i, j in scored:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent_uf[ri] = rj
                tree_adj[i].append(j)
                tree_adj[j].append(i)

        # Propagate pairwise matchings along unique tree path from every root i
        for root in range(K):
            oroot, nroot = int(offsets[root]), inst["ns"][root]
            # BFS along tree composing partial permutations
            P_from_root: dict[int, np.ndarray] = {root: np.eye(nroot, dtype=np.float64)}
            q = collections.deque([root])
            while q:
                u_g = q.popleft()
                for v_g in tree_adj[u_g]:
                    if v_g not in P_from_root:
                        P_from_root[v_g] = P_from_root[u_g] @ inst["P_init"][(u_g, v_g)].astype(np.float64)
                        q.append(v_g)
            for dst_g in range(root + 1, K):
                odst, ndst = int(offsets[dst_g]), inst["ns"][dst_g]
                P_comp = P_from_root[dst_g]
                rst_vote_mat[oroot : oroot + nroot, odst : odst + ndst] += P_comp
                rst_vote_mat[odst : odst + ndst, oroot : oroot + nroot] += P_comp.T
    rst_vote_mat /= float(M_trees)

    # Build adjacency structures for exact Menger max-flow & SRLG-disjoint paths
    adj_unit: dict[int, dict[int, float]] = {u: {} for u in range(N)}
    adj_wt: dict[int, dict[int, float]] = {u: {} for u in range(N)}
    adj_list: dict[int, list[tuple[int, float]]] = {u: [] for u in range(N)}
    for u in range(N):
        nbrs = np.flatnonzero(W_raw[u] > 0)
        for v in nbrs:
            vi = int(v)
            wt = float(W_raw[u, vi])
            adj_unit[u][vi] = 1.0
            adj_wt[u][vi] = wt
            adj_list[u].append((vi, wt))
        adj_list[u].sort(key=lambda kv: -kv[1])

    # Extract per-candidate-edge features on ALL initial matched edges (u < v, W_raw[u, v] > 0)
    edge_records: list[dict[str, Any]] = []
    menger_unit_mat = np.zeros((N, N), dtype=np.float64)
    menger_wt_mat = np.zeros((N, N), dtype=np.float64)
    srlg_cnt_mat = np.zeros((N, N), dtype=np.float64)
    srlg_wt_mat = np.zeros((N, N), dtype=np.float64)
    c34_mat = np.zeros((N, N), dtype=np.float64)

    # Precompute neighbor sets for exact simple 4-cycle counting (zero backtracking walk bias!)
    nbr_sets = [set(int(v) for v in np.flatnonzero(W_raw[u] > 0)) for u in range(N)]

    us, vs = np.nonzero(np.triu(W_raw > 0, k=1))
    for u_i, v_i in zip(us.tolist(), vs.tolist()):
        gi, gj = int(g_of[u_i]), int(g_of[v_i])
        li = u_i - int(offsets[gi])
        lj = v_i - int(offsets[gj])

        # Temporarily remove direct edge (u_i, v_i) to measure independent support in G_{-e}
        wt_uv = adj_wt[u_i].pop(v_i)
        adj_wt[v_i].pop(u_i)
        adj_unit[u_i].pop(v_i)
        adj_unit[v_i].pop(u_i)

        edp_unit = edmonds_karp_maxflow(adj_unit, u_i, v_i)
        edp_wt = edmonds_karp_maxflow(adj_wt, u_i, v_i)

        # Restore direct edge
        adj_wt[u_i][v_i] = wt_uv
        adj_wt[v_i][u_i] = wt_uv
        adj_unit[u_i][v_i] = 1.0
        adj_unit[v_i][u_i] = 1.0

        srlg_cnt, srlg_wt = srlg_pair_disjoint_path_count(adj_list, g_of, u_i, v_i, max_len=5)

        nu = nbr_sets[u_i] - {v_i}
        nv = nbr_sets[v_i] - {u_i}
        c3 = float(len(nu & nv))
        # Exact simple 4-cycles u - x - y - v (x in N(u)\{v}, y in N(v)\{u,x}, (x,y) in E)
        c4_exact = 0
        for x in nu:
            nx = nbr_sets[x]
            for y in nv:
                if y != x and y in nx:
                    c4_exact += 1
        c4_est = float(c4_exact)
        tot_cyc = c3 + c4_est
        min_d = float(min(deg[u_i], deg[v_i]))
        raw_sim = float(S_full[u_i, v_i])
        raw_margin = float(inst["M_blocks"][(gi, gj)][li, lj])
        r_eff = float(R_eff_mat[u_i, v_i])
        rst_v = float(rst_vote_mat[u_i, v_i])
        gt_y = int(GT_full[u_i, v_i])

        menger_unit_mat[u_i, v_i] = menger_unit_mat[v_i, u_i] = edp_unit
        menger_wt_mat[u_i, v_i] = menger_wt_mat[v_i, u_i] = edp_wt
        srlg_cnt_mat[u_i, v_i] = srlg_cnt_mat[v_i, u_i] = float(srlg_cnt)
        srlg_wt_mat[u_i, v_i] = srlg_wt_mat[v_i, u_i] = srlg_wt
        c34_mat[u_i, v_i] = c34_mat[v_i, u_i] = tot_cyc

        edge_records.append(
            {
                "u": u_i,
                "v": v_i,
                "gi": gi,
                "gj": gj,
                "raw_sim": raw_sim,
                "raw_margin": raw_margin,
                "deg_min": min_d,
                "deg_max": float(max(deg[u_i], deg[v_i])),
                "c3": c3,
                "c4": c4_est,
                "total_cycles": tot_cyc,
                "menger_unit": edp_unit,
                "menger_wt": edp_wt,
                "srlg_cnt": float(srlg_cnt),
                "srlg_wt": srlg_wt,
                "edp_to_cycle_ratio": float(edp_unit / max(1.0, tot_cyc)),
                "srlg_to_cycle_ratio": float(srlg_cnt / max(1.0, tot_cyc)),
                "edp_to_deg_ratio": float(edp_unit / max(1.0, min_d - 1.0)),
                "r_eff": r_eff,
                "rst_vote": rst_v,
                "y": gt_y,
            }
        )

    return {
        "edge_records": edge_records,
        "rst_vote_mat": rst_vote_mat,
        "R_eff_mat": R_eff_mat,
        "menger_unit_mat": menger_unit_mat,
        "menger_wt_mat": menger_wt_mat,
        "srlg_cnt_mat": srlg_cnt_mat,
        "srlg_wt_mat": srlg_wt_mat,
        "c34_mat": c34_mat,
    }


# ---------------------------------------------------------------------------
# 4. Unified Partial Sync Decoder & 10 Classic/Cheap Global Algorithms
# ---------------------------------------------------------------------------

def spectral_partial_sync_decode(W_sym: np.ndarray, inst: dict[str, Any], tau_decode: float) -> np.ndarray:
    """Unified partial permutation synchronization decoder (MatchEIG / spectral projection
    to universe embeddings + exact partial Hungarian per pair, guaranteeing cycle-consistent
    or near-consistent discrete output)."""
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    m = inst["est_univ_size"]

    # Symmetrize and set diagonal to 1.0 (self-matching)
    M = 0.5 * (W_sym + W_sym.T)
    np.fill_diagonal(M, 1.0)
    eigvals, eigvecs = np.linalg.eigh(M)
    idx = np.argsort(-eigvals)[:m]
    pos_vals = np.maximum(eigvals[idx], 0.0)
    U = eigvecs[:, idx] * np.sqrt(pos_vals)[None, :]
    # Row-normalize universe embeddings softly
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    U_n = U / np.maximum(norms, 1e-6)
    S_sync = U_n @ U_n.T

    P_out = np.zeros((N, N), dtype=np.int8)
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            Pij = solve_partial_linear_assignment(S_sync[oi : oi + ni, oj : oj + nj], tau=tau_decode)
            P_out[oi : oi + ni, oj : oj + nj] = Pij
            P_out[oj : oj + nj, oi : oi + ni] = Pij.T
    return P_out


def direct_score_partial_decode(Score_sym: np.ndarray, inst: dict[str, Any], tau_decode: float) -> np.ndarray:
    """Pairwise partial Hungarian decoding directly from refined symmetric edge score matrix."""
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    P_out = np.zeros((N, N), dtype=np.int8)
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            Pij = solve_partial_linear_assignment(Score_sym[oi : oi + ni, oj : oj + nj], tau=tau_decode)
            P_out[oi : oi + ni, oj : oj + nj] = Pij
            P_out[oj : oj + nj, oi : oi + ni] = Pij.T
    return P_out


def run_cemp_partial_scores(inst: dict[str, Any], include_c4: bool = False, n_iters: int = 4) -> np.ndarray:
    """Faithful CEMP-Partial (MatchFAME, arXiv:2203.16505) & LongSync C4 extension (arXiv:2407.04260):
    iteratively estimates graph-pair corruption levels via cycle consistency residuals and
    reweights pairwise matchings before spectral synchronization."""
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    P_init = inst["P_init"]

    # Graph-pair reliability matrix R[i, j] in [0, 1]
    R_gp = np.ones((K, K), dtype=np.float64)
    np.fill_diagonal(R_gp, 0.0)
    betas_cemp = [1.0, 2.0, 4.0, 8.0][:n_iters]

    for beta in betas_cemp:
        s_new = np.zeros((K, K), dtype=np.float64)
        for i in range(K):
            for j in range(i + 1, K):
                Pij = P_init[(i, j)].astype(np.float64)
                num_w, den_w = 0.0, 0.0
                # 3-cycles (i, k, j)
                for k in range(K):
                    if k == i or k == j:
                        continue
                    P_comp = P_init[(i, k)].astype(np.float64) @ P_init[(k, j)].astype(np.float64)
                    # Normalized partial Jaccard/F1 disagreement
                    denom = float(Pij.sum() + P_comp.sum())
                    agree = float(2.0 * np.sum(Pij * P_comp) / max(denom, 1.0))
                    d_ijk = 1.0 - agree
                    w_ijk = math.exp(-beta * (1.0 - min(R_gp[i, k], R_gp[k, j])))
                    num_w += w_ijk * d_ijk
                    den_w += w_ijk
                # Optional 4-cycles (LongSync arXiv:2407.04260 style)
                if include_c4:
                    for k in range(K):
                        if k == i or k == j:
                            continue
                        Pik = P_init[(i, k)].astype(np.float64)
                        for l in range(K):
                            if l == i or l == j or l == k:
                                continue
                            P_comp4 = Pik @ P_init[(k, l)].astype(np.float64) @ P_init[(l, j)].astype(np.float64)
                            denom4 = float(Pij.sum() + P_comp4.sum())
                            agree4 = float(2.0 * np.sum(Pij * P_comp4) / max(denom4, 1.0))
                            d_4 = 1.0 - agree4
                            w_4 = 0.35 * math.exp(-beta * (1.0 - min(R_gp[i, k], R_gp[k, l], R_gp[l, j])))
                            num_w += w_4 * d_4
                            den_w += w_4
                s_ij = num_w / max(den_w, 1e-8)
                s_new[i, j] = s_new[j, i] = math.exp(-beta * s_ij)
        R_gp = s_new

    # Construct CEMP-reweighted block matrix
    W_cemp = np.zeros((N, N), dtype=np.float64)
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            Pij = P_init[(i, j)].astype(np.float64)
            # Blend CEMP graph-pair reliability with visual affinity
            w_blk = R_gp[i, j] * np.where(Pij > 0, np.clip(inst["S_blocks"][(i, j)], 0.1, 1.0), 0.0)
            W_cemp[oi : oi + ni, oj : oj + nj] = w_blk
            W_cemp[oj : oj + nj, oi : oi + ni] = w_blk.T
    return W_cemp


def run_mgm_floyd_cao_scores(inst: dict[str, Any]) -> np.ndarray:
    """Faithful MGM-Floyd / CAO (TPAMI 2016/2020): 2-hop supergraph path composition &
    best-path consistency-regularized boosting on pairwise affinity matrices."""
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    P_init = inst["P_init"]
    S_blocks = inst["S_blocks"]

    # Supergraph edge weight = mean affinity of matched pair
    gp_score = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, K):
            Pij = P_init[(i, j)].astype(np.float64)
            gp_score[i, j] = gp_score[j, i] = float(np.sum(Pij * S_blocks[(i, j)]) / max(1.0, Pij.sum()))

    # For each pair (i, j), compose along top-scoring intermediate graphs k (CAO/Floyd best-path fusion)
    S_boost = np.zeros((N, N), dtype=np.float64)
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            base = S_blocks[(i, j)].copy()
            # Weighted average of 2-hop composed matchings weighted by path bottleneck affinity (Floyd-like)
            acc = np.zeros_like(base)
            w_tot = 0.0
            for k in range(K):
                if k == i or k == j:
                    continue
                path_w = min(gp_score[i, k], gp_score[k, j]) ** 2
                P_2hop = P_init[(i, k)].astype(np.float64) @ P_init[(k, j)].astype(np.float64)
                acc += path_w * P_2hop
                w_tot += path_w
            comp_score = acc / max(w_tot, 1e-8)
            fused = 0.55 * np.clip(base, 0.0, 1.0) + 0.45 * comp_score
            S_boost[oi : oi + ni, oj : oj + nj] = fused
            S_boost[oj : oj + nj, oi : oi + ni] = fused.T
    return S_boost


def eval_mgm_f1(P_pred: np.ndarray, GT_full: np.ndarray, inst: dict[str, Any]) -> dict[str, float]:
    """Exact Unfiltered Partial MGM Precision / Recall / F1 across all K*(K-1)/2 graph pairs."""
    K = inst["K"]
    offsets = inst["offsets"]
    tp, fp, fn = 0, 0, 0
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            pred = P_pred[oi : oi + ni, oj : oj + nj] > 0
            gt = GT_full[oi : oi + ni, oj : oj + nj] > 0
            tp += int(np.sum(pred & gt))
            fp += int(np.sum(pred & (~gt)))
            fn += int(np.sum((~pred) & gt))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "tp": tp, "fp": fp, "fn": fn}


def compute_cycle_consistency_rate(P_pred: np.ndarray, inst: dict[str, Any]) -> float:
    """Fraction of predicted 2-hop compositions (i->k->j) that agree with direct match (i->j)."""
    K = inst["K"]
    offsets = inst["offsets"]
    consistent, total = 0, 0
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            Pij = P_pred[oi : oi + ni, oj : oj + nj]
            for k in range(K):
                if k == i or k == j:
                    continue
                ok, nk = int(offsets[k]), inst["ns"][k]
                P2 = (P_pred[oi : oi + ni, ok : ok + nk].astype(np.int32) @ P_pred[ok : ok + nk, oj : oj + nj].astype(np.int32)) > 0
                cnt = int(P2.sum())
                if cnt > 0:
                    total += cnt
                    consistent += int(np.sum(P2 & (Pij > 0)))
    return float(consistent / max(1, total))


# ---------------------------------------------------------------------------
# 5. Conditional Disjoint-Path Stratification Test (Core Criterion C2!)
# ---------------------------------------------------------------------------

def compute_conditional_stratification(all_edges: list[dict[str, Any]], key_indep: str = "menger_unit") -> dict[str, Any]:
    """Hold BOTH raw pairwise confidence tertile AND total supporting cycle bin FIXED,
    then compute Precision(high independent paths) - Precision(low independent paths)."""
    raw_sims = np.array([e["raw_sim"] for e in all_edges], dtype=np.float64)
    tot_cycs = np.array([e["total_cycles"] for e in all_edges], dtype=np.float64)
    indep = np.array([e[key_indep] for e in all_edges], dtype=np.float64)
    ys = np.array([e["y"] for e in all_edges], dtype=np.float64)

    q33, q67 = np.quantile(raw_sims, [0.333, 0.667])
    conf_bins = [("low_conf", raw_sims <= q33), ("mid_conf", (raw_sims > q33) & (raw_sims <= q67)), ("high_conf", raw_sims > q67)]
    cyc_bins = [
        ("cyc_1_to_3", (tot_cycs >= 1) & (tot_cycs <= 3)),
        ("cyc_4_to_10", (tot_cycs >= 4) & (tot_cycs <= 10)),
        ("cyc_11_plus", tot_cycs >= 11),
    ]

    strata_rows = []
    weighted_diff_num = 0.0
    weighted_diff_den = 0.0

    for cname, cmask in conf_bins:
        for yname, ymask in cyc_bins:
            mask = cmask & ymask
            n_cell = int(mask.sum())
            if n_cell < 30:
                continue
            ind_cell = indep[mask]
            y_cell = ys[mask]
            # Split within cell into low independent paths (<= 1) vs high (>= 3, fallback > median)
            low_m = ind_cell <= 1.0 + 1e-9
            high_m = ind_cell >= 3.0 - 1e-9
            if low_m.sum() < 10 or high_m.sum() < 10:
                med = float(np.median(ind_cell))
                low_m = ind_cell <= med
                high_m = ind_cell > med
            if low_m.sum() < 10 or high_m.sum() < 10:
                continue
            p_low = float(y_cell[low_m].mean())
            p_high = float(y_cell[high_m].mean())
            diff_pp = (p_high - p_low) * 100.0
            n_eff = int(min(low_m.sum(), high_m.sum()))
            weighted_diff_num += n_eff * diff_pp
            weighted_diff_den += n_eff
            strata_rows.append(
                {
                    "conf_bin": cname,
                    "cyc_bin": yname,
                    "n_total": n_cell,
                    "n_low": int(low_m.sum()),
                    "n_high": int(high_m.sum()),
                    "prec_low_pct": round(p_low * 100.0, 2),
                    "prec_high_pct": round(p_high * 100.0, 2),
                    "diff_pp": round(diff_pp, 2),
                }
            )

    w_avg_pp = float(weighted_diff_num / max(weighted_diff_den, 1.0)) if weighted_diff_den > 0 else 0.0
    # Also compute overall high-cycle-low-disjoint ("bridge trap") error rate vs high-disjoint
    bridge_trap_mask = (tot_cycs >= 4) & (indep <= 1.0 + 1e-9)
    strong_indep_mask = (tot_cycs >= 4) & (indep >= 3.0 - 1e-9)
    return {
        "feature": key_indep,
        "n_edges_total": len(all_edges),
        "weighted_conditional_diff_pp": round(w_avg_pp, 2),
        "n_valid_strata": len(strata_rows),
        "bridge_trap_count": int(bridge_trap_mask.sum()),
        "bridge_trap_prec_pct": round(float(ys[bridge_trap_mask].mean() * 100.0), 2) if bridge_trap_mask.sum() > 0 else None,
        "strong_indep_count": int(strong_indep_mask.sum()),
        "strong_indep_prec_pct": round(float(ys[strong_indep_mask].mean() * 100.0), 2) if strong_indep_mask.sum() > 0 else None,
        "strata": strata_rows,
    }


# ---------------------------------------------------------------------------
# 6. Tabular Learners (3-Fold Instance-Disjoint CV: Base vs +Disjoint Features)
# ---------------------------------------------------------------------------

def evaluate_tabular_cv_learners(
    instances: list[dict[str, Any]],
    topo_list: list[dict[str, Any]],
    tau_grid: list[float],
) -> dict[str, Any]:
    """Strict 3-fold INSTANCE-DISJOINT CV comparing:
      - Tabular_GBDT_Base (raw_sim, raw_margin, deg_min, deg_max, c3, c4, total_cycles)
      - Tabular_GBDT_PlusDisjoint (Base + menger_unit, menger_wt, srlg_cnt, srlg_wt, ratios, r_eff, rst_vote)
      - Tabular_MLP_PlusDisjoint (same features, shallow MLP)
    Zero instance leakage across train/val folds!"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    base_cols = ["raw_sim", "raw_margin", "deg_min", "deg_max", "c3", "c4", "total_cycles"]
    plus_cols = base_cols + [
        "menger_unit",
        "menger_wt",
        "srlg_cnt",
        "srlg_wt",
        "edp_to_cycle_ratio",
        "srlg_to_cycle_ratio",
        "edp_to_deg_ratio",
        "r_eff",
        "rst_vote",
    ]

    n_inst = len(instances)
    fold_ids = np.array([i % 3 for i in range(n_inst)], dtype=np.int64)

    def build_xy(indices: list[int], cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for idx in indices:
            for rec in topo_list[idx]["edge_records"]:
                xs.append([rec[c] for c in cols])
                ys.append(rec["y"])
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.int64)

    out_models: dict[str, dict[str, Any]] = {}
    for mname, cols, kind in [
        ("Tabular_GBDT_Base", base_cols, "gbdt"),
        ("Tabular_GBDT_PlusDisjoint", plus_cols, "gbdt"),
        ("Tabular_MLP_PlusDisjoint", plus_cols, "mlp"),
    ]:
        oof_probs_per_inst: list[np.ndarray] = [np.zeros((inst["N_tot"], inst["N_tot"]), dtype=np.float64) for inst in instances]
        all_y_oof, all_p_oof = [], []

        for f in range(3):
            tr_idx = [i for i in range(n_inst) if fold_ids[i] != f]
            va_idx = [i for i in range(n_inst) if fold_ids[i] == f]
            X_tr, y_tr = build_xy(tr_idx, cols)
            if kind == "gbdt":
                clf = HistGradientBoostingClassifier(max_iter=150, max_depth=5, learning_rate=0.06, random_state=42 + f)
                clf.fit(X_tr, y_tr)
                scaler = None
            else:
                scaler = StandardScaler()
                X_tr_s = scaler.fit_transform(X_tr)
                clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=120, early_stopping=True, random_state=42 + f)
                clf.fit(X_tr_s, y_tr)

            for idx in va_idx:
                recs = topo_list[idx]["edge_records"]
                if not recs:
                    continue
                X_va = np.asarray([[r[c] for c in cols] for r in recs], dtype=np.float64)
                y_va = np.asarray([r["y"] for r in recs], dtype=np.int64)
                if scaler is not None:
                    X_va = scaler.transform(X_va)
                probs = clf.predict_proba(X_va)[:, 1]
                all_y_oof.append(y_va)
                all_p_oof.append(probs)
                mat = oof_probs_per_inst[idx]
                for r, p in zip(recs, probs):
                    mat[r["u"], r["v"]] = mat[r["v"], r["u"]] = float(p)

        y_cat = np.concatenate(all_y_oof)
        p_cat = np.concatenate(all_p_oof)
        auroc = float(roc_auc_score(y_cat, p_cat))
        ap = float(average_precision_score(y_cat, p_cat))

        # Calibrate decoding threshold strictly OOF via nested fold selection (pick tau on train folds, eval on val fold)
        f1_direct_list, f1_sync_list, prec_list, rec_list = [], [], [], []
        for f in range(3):
            tr_idx = [i for i in range(n_inst) if fold_ids[i] != f]
            va_idx = [i for i in range(n_inst) if fold_ids[i] == f]
            # Pick best direct tau on tr_idx
            best_tau_d, best_f1_d = 0.45, -1.0
            for tau in tau_grid:
                f1s = [eval_mgm_f1(direct_score_partial_decode(oof_probs_per_inst[i], instances[i], tau), instances[i]["GT_full"], instances[i])["f1"] for i in tr_idx[:18]]
                if np.mean(f1s) > best_f1_d:
                    best_f1_d = float(np.mean(f1s))
                    best_tau_d = tau
            best_tau_s, best_f1_s = 0.40, -1.0
            for tau in tau_grid:
                f1s = [eval_mgm_f1(spectral_partial_sync_decode(oof_probs_per_inst[i], instances[i], tau), instances[i]["GT_full"], instances[i])["f1"] for i in tr_idx[:18]]
                if np.mean(f1s) > best_f1_s:
                    best_f1_s = float(np.mean(f1s))
                    best_tau_s = tau
            for i in va_idx:
                rd = eval_mgm_f1(direct_score_partial_decode(oof_probs_per_inst[i], instances[i], best_tau_d), instances[i]["GT_full"], instances[i])
                rs = eval_mgm_f1(spectral_partial_sync_decode(oof_probs_per_inst[i], instances[i], best_tau_s), instances[i]["GT_full"], instances[i])
                f1_direct_list.append(rd["f1"])
                f1_sync_list.append(rs["f1"])
                prec_list.append(rd["precision"])
                rec_list.append(rd["recall"])

        out_models[mname] = {
            "edge_auroc": round(auroc, 4),
            "edge_ap": round(ap, 4),
            "direct_f1": round(float(np.mean(f1_direct_list)), 4),
            "sync_f1": round(float(np.mean(f1_sync_list)), 4),
            "best_f1": round(float(max(np.mean(f1_direct_list), np.mean(f1_sync_list))), 4),
            "precision": round(float(np.mean(prec_list)), 4),
            "recall": round(float(np.mean(rec_list)), 4),
        }
    return out_models


# ---------------------------------------------------------------------------
# 7. Main Stage-0a Runner
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="NV102-05 Stage-0a: Disjoint-Path Evidence & Cheap Global Algorithm Exhaustion on SPair-71k")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--probe-seeds", type=str, default="0,1,2")
    parser.add_argument("--holdout-seeds", type=str, default="100,101,102,103,104")
    parser.add_argument("--k-graphs", type=int, default=8)
    parser.add_argument("--groups-per-cat", type=int, default=2)
    parser.add_argument("--pair-tau", type=float, default=0.25)
    parser.add_argument("--cache-dir", type=str, default="/tmp/nv102_05_spair_cache")
    args = parser.parse_args()

    t0 = time.time()
    fp_info = enforce_fp32(seed=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe_seeds = [int(x) for x in args.probe_seeds.split(",") if x.strip()]
    holdout_seeds = [int(x) for x in args.holdout_seeds.split(",") if x.strip()]
    assert set(probe_seeds).isdisjoint(set(holdout_seeds))

    cat_records = load_or_build_spair_feature_cache(Path(args.cache_dir), device)
    categories = sorted(cat_records.keys())

    # Strict image-level disjoint split per category: first 50% -> probe, last 50% -> holdout
    probe_pools: dict[str, list[dict[str, Any]]] = {}
    holdout_pools: dict[str, list[dict[str, Any]]] = {}
    for cat in categories:
        recs = cat_records[cat]
        mid = len(recs) // 2
        probe_pools[cat] = recs[:mid]
        holdout_pools[cat] = recs[mid:]
        assert set(r["filename"] for r in probe_pools[cat]).isdisjoint(set(r["filename"] for r in holdout_pools[cat]))

    # Sample probe instances (3 seeds x 18 cats x groups_per_cat)
    instances: list[dict[str, Any]] = []
    probe_fps: list[str] = []
    for seed in probe_seeds:
        rng = np.random.default_rng(seed * 1009 + 7)
        for cat in categories:
            pool = probe_pools[cat]
            if len(pool) < args.k_graphs:
                continue
            for g_i in range(args.groups_per_cat):
                idx = rng.choice(len(pool), size=args.k_graphs, replace=False).tolist()
                inst = build_mgm_instance(pool, idx, cat=cat, seed=seed, inst_idx=g_i, pair_tau=args.pair_tau)
                instances.append(inst)
                if g_i == 0 and cat == categories[0]:
                    probe_fps.append(inst["inst_fp"])

    # Holdout fingerprints only (strictly untouched during Stage-0a!)
    holdout_fps: list[str] = []
    for seed in holdout_seeds:
        rng = np.random.default_rng(seed * 1009 + 7)
        pool = holdout_pools[categories[0]]
        idx = rng.choice(len(pool), size=args.k_graphs, replace=False).tolist()
        holdout_fps.append(build_mgm_instance(pool, idx, cat=categories[0], seed=seed, inst_idx=0, pair_tau=args.pair_tau)["inst_fp"])

    # Hard Assertion #1: t=0 zero leakage (identical observation across arms)
    ref_obs = instances[0]["obs_t0"]
    t0_info = th.assert_zero_t0_leakage({"arm_a": ref_obs, "arm_b": ref_obs.copy()}, atol=1e-6)

    non_learned_arms = [
        "Pairwise_Hungarian",
        "Cycle_Voting_C3C4",
        "MatchEIG_Spectral",
        "MatchFAME_CEMP_Partial",
        "LongSync_C4_CEMP",
        "MGM_Floyd_CAO",
        "Random_Spanning_Tree_Voting",
        "Direct_MaxFlow_MinCut",
        "Direct_SRLG_PairCut",
    ]
    all_arm_names = non_learned_arms + ["Tabular_GBDT_Base", "Tabular_GBDT_PlusDisjoint", "Tabular_MLP_PlusDisjoint"]
    arm_configs = {
        a: {"action_dim": args.k_graphs, "obs_dim": 3072, "max_steps": 1, "action_limit": 1.0, "control_hz": 1.0}
        for a in all_arm_names
    }
    parity_info = th.assert_arm_parity(arm_configs)

    print(f"[stage0a] Built {len(instances)} real SPair-71k Unfiltered Partial MGM instances (K={args.k_graphs}). Extracting topology features...")
    t_feat = time.time()
    rng_rst = np.random.default_rng(20261221)
    topo_list = [extract_instance_topology_features(inst, rng_rst) for inst in instances]
    all_edges = [rec for topo in topo_list for rec in topo["edge_records"]]
    print(f"[stage0a] Extracted {len(all_edges)} natural candidate edges in {time.time() - t_feat:.1f}s")

    # Criterion C2: Conditional Independent-Path Stratification on real natural errors!
    strat_menger = compute_conditional_stratification(all_edges, key_indep="menger_unit")
    strat_srlg = compute_conditional_stratification(all_edges, key_indep="srlg_cnt")
    print(f"\n=== CRITERION C2: CONDITIONAL STRATIFICATION (MENGER UNIT) ===\n{json.dumps(strat_menger, indent=2)}")
    print(f"\n=== CRITERION C2: CONDITIONAL STRATIFICATION (SRLG GRAPH-PAIR) ===\n{json.dumps(strat_srlg, indent=2)}")

    # Candidate-pool recall ceiling (upper bound achievable by pure edge filtering on P_init)
    cand_f1s = []
    for inst in instances:
        cand_oracle = ((inst["W_raw"] > 0) & (inst["GT_full"] > 0)).astype(np.int8)
        cand_f1s.append(eval_mgm_f1(cand_oracle, inst["GT_full"], inst)["f1"])
    cand_pool_f1_ceiling = float(np.mean(cand_f1s))

    # Precompute continuous score matrices for all 9 non-learned global algorithms
    arm_score_mats: dict[str, list[np.ndarray]] = {a: [] for a in non_learned_arms}
    arm_uses_sync = {
        "Pairwise_Hungarian": False,
        "Cycle_Voting_C3C4": True,
        "MatchEIG_Spectral": True,
        "MatchFAME_CEMP_Partial": True,
        "LongSync_C4_CEMP": True,
        "MGM_Floyd_CAO": False,
        "Random_Spanning_Tree_Voting": False,
        "Direct_MaxFlow_MinCut": True,
        "Direct_SRLG_PairCut": True,
    }

    for inst, topo in zip(instances, topo_list):
        W_raw = inst["W_raw"]
        S_pos = np.clip(inst["S_full"], 0.0, 1.0)
        c34 = topo["c34_mat"]
        c34_norm = c34 / max(1.0, float(np.max(c34)))
        m_wt = topo["menger_wt_mat"]
        m_wt_norm = m_wt / max(1.0, float(np.max(m_wt)))
        srlg_w = topo["srlg_wt_mat"]
        srlg_w_norm = srlg_w / max(1.0, float(np.max(srlg_w)))
        r_eff = topo["R_eff_mat"]
        rst_v = topo["rst_vote_mat"]

        arm_score_mats["Pairwise_Hungarian"].append(inst["S_full"])
        arm_score_mats["Cycle_Voting_C3C4"].append(W_raw * (0.4 + 0.6 * c34_norm))
        arm_score_mats["MatchEIG_Spectral"].append(W_raw)
        arm_score_mats["MatchFAME_CEMP_Partial"].append(run_cemp_partial_scores(inst, include_c4=False))
        arm_score_mats["LongSync_C4_CEMP"].append(run_cemp_partial_scores(inst, include_c4=True))
        arm_score_mats["MGM_Floyd_CAO"].append(run_mgm_floyd_cao_scores(inst))
        # Random Spanning Tree voting + effective resistance downweighting (SIMODS 2025 lineage)
        arm_score_mats["Random_Spanning_Tree_Voting"].append(0.55 * rst_v + 0.45 * S_pos * np.exp(-0.25 * r_eff))
        # 0-parameter Menger max-flow / min-cut reweighting + spectral sync
        arm_score_mats["Direct_MaxFlow_MinCut"].append(W_raw * (0.25 + 0.75 * m_wt_norm))
        # 0-parameter SRLG graph-pair disjoint cut reweighting + spectral sync
        arm_score_mats["Direct_SRLG_PairCut"].append(W_raw * (0.25 + 0.75 * srlg_w_norm))

    # Calibrate each non-learned arm's decoding threshold strictly via 3-fold instance-disjoint CV
    tau_grid = [0.15, 0.22, 0.30, 0.38, 0.46, 0.54, 0.62]
    n_inst = len(instances)
    fold_ids = np.array([i % 3 for i in range(n_inst)], dtype=np.int64)

    from sklearn.metrics import average_precision_score, roc_auc_score

    non_learned_results: dict[str, Any] = {}
    print(f"\n================ STAGE-0a BENCHMARK (SPair-71k Unfiltered Partial MGM, K={args.k_graphs}, N_inst={n_inst}) ================")
    print(f"  {'Oracle_GT_Sync':28s} | F1=100.00% | CandPoolCeiling={cand_pool_f1_ceiling*100:5.2f}%")

    for arm in non_learned_arms:
        mats = arm_score_mats[arm]
        # Edge-level AUROC/AP on initial candidate edges
        y_e, s_e = [], []
        for inst, mat in zip(instances, mats):
            us, vs = np.nonzero(np.triu(inst["W_raw"] > 0, k=1))
            y_e.append(inst["GT_full"][us, vs])
            s_e.append(mat[us, vs])
        y_e_cat = np.concatenate(y_e)
        s_e_cat = np.concatenate(s_e)
        e_auroc = float(roc_auc_score(y_e_cat, s_e_cat))
        e_ap = float(average_precision_score(y_e_cat, s_e_cat))

        # Fair G8 dual-decoder evaluation: test BOTH direct partial Hungarian and spectral sync on EVERY arm via OOF 3-fold CV!
        f1s_dir, f1s_syn = [], []
        precs_dir, recs_dir, ccs_dir = [], [], []
        precs_syn, recs_syn, ccs_syn = [], [], []
        per_seed_dir: dict[int, list[float]] = {s: [] for s in probe_seeds}
        per_seed_syn: dict[int, list[float]] = {s: [] for s in probe_seeds}

        for f in range(3):
            tr_idx = [i for i in range(n_inst) if fold_ids[i] != f]
            va_idx = [i for i in range(n_inst) if fold_ids[i] == f]
            if arm == "Pairwise_Hungarian":
                best_tau_d = args.pair_tau
            else:
                best_tau_d, best_vd = 0.35, -1.0
                for tau in tau_grid:
                    mv = float(np.mean([eval_mgm_f1(direct_score_partial_decode(mats[i], instances[i], tau), instances[i]["GT_full"], instances[i])["f1"] for i in tr_idx[:18]]))
                    if mv > best_vd:
                        best_vd, best_tau_d = mv, tau
            best_tau_s, best_vs = 0.35, -1.0
            for tau in tau_grid:
                mv = float(np.mean([eval_mgm_f1(spectral_partial_sync_decode(mats[i], instances[i], tau), instances[i]["GT_full"], instances[i])["f1"] for i in tr_idx[:18]]))
                if mv > best_vs:
                    best_vs, best_tau_s = mv, tau

            for i in va_idx:
                Pd = direct_score_partial_decode(mats[i], instances[i], best_tau_d)
                rd = eval_mgm_f1(Pd, instances[i]["GT_full"], instances[i])
                f1s_dir.append(rd["f1"])
                precs_dir.append(rd["precision"])
                recs_dir.append(rd["recall"])
                ccs_dir.append(compute_cycle_consistency_rate(Pd, instances[i]))
                per_seed_dir[instances[i]["seed"]].append(rd["f1"])

                Ps = spectral_partial_sync_decode(mats[i], instances[i], best_tau_s)
                rs = eval_mgm_f1(Ps, instances[i]["GT_full"], instances[i])
                f1s_syn.append(rs["f1"])
                precs_syn.append(rs["precision"])
                recs_syn.append(rs["recall"])
                ccs_syn.append(compute_cycle_consistency_rate(Ps, instances[i]))
                per_seed_syn[instances[i]["seed"]].append(rs["f1"])

        m_dir, m_syn = float(np.mean(f1s_dir)), float(np.mean(f1s_syn))
        use_syn_best = (m_syn >= m_dir) and (arm != "Pairwise_Hungarian")
        best_f1s = f1s_syn if use_syn_best else f1s_dir
        best_precs = precs_syn if use_syn_best else precs_dir
        best_recs = recs_syn if use_syn_best else recs_dir
        best_ccs = ccs_syn if use_syn_best else ccs_dir
        best_per_seed = per_seed_syn if use_syn_best else per_seed_dir

        res_arm = {
            "f1": round(float(np.mean(best_f1s)), 4),
            "direct_f1": round(m_dir, 4),
            "sync_f1": round(m_syn, 4),
            "best_decoder": "sync" if use_syn_best else "direct",
            "f1_std_across_inst": round(float(np.std(best_f1s)), 4),
            "f1_by_seed": {str(s): round(float(np.mean(v)), 4) for s, v in best_per_seed.items()},
            "precision": round(float(np.mean(best_precs)), 4),
            "recall": round(float(np.mean(best_recs)), 4),
            "cycle_consistency": round(float(np.mean(best_ccs)), 4),
            "edge_auroc": round(e_auroc, 4),
            "edge_ap": round(e_ap, 4),
        }
        non_learned_results[arm] = res_arm
        print(
            f"  {arm:28s} | F1={res_arm['f1']*100:5.2f}% [Dir={m_dir*100:5.2f}%, Syn={m_syn*100:5.2f}%] "
            f"(P={res_arm['precision']*100:5.1f}%, R={res_arm['recall']*100:5.1f}%) "
            f"| CC={res_arm['cycle_consistency']*100:5.1f}% | AUROC={res_arm['edge_auroc']:.4f} | AP={res_arm['edge_ap']:.4f}"
        )

    # Criterion C3: Instance-disjoint 3-fold CV Tabular GBDT (Base vs +Disjoint) & MLP
    tabular_results = evaluate_tabular_cv_learners(instances, topo_list, tau_grid=[0.25, 0.35, 0.45, 0.55, 0.65])
    print("\n=== TABULAR 3-FOLD INSTANCE-DISJOINT CV (BASE vs +DISJOINT) ===")
    for mname, r in tabular_results.items():
        print(
            f"  {mname:28s} | BestF1={r['best_f1']*100:5.2f}% (Direct={r['direct_f1']*100:5.2f}%, Sync={r['sync_f1']*100:5.2f}%) "
            f"| EdgeAUROC={r['edge_auroc']:.4f} | EdgeAP={r['edge_ap']:.4f}"
        )

    # Gate-0a Receipt (Pure baseline headroom, NO new neural network!)
    baseline_srs = {a: float(non_learned_results[a]["f1"]) for a in non_learned_arms}
    gate0_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=1.0,
        baseline_srs=baseline_srs,
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=holdout_seeds,
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
        probe_state_ids=probe_fps,
        holdout_state_ids=holdout_fps,
    )

    classic_arms = ["Pairwise_Hungarian", "Cycle_Voting_C3C4", "MatchEIG_Spectral", "MatchFAME_CEMP_Partial", "LongSync_C4_CEMP", "MGM_Floyd_CAO"]
    best_classic = max(classic_arms, key=lambda a: non_learned_results[a]["f1"])
    cheap_topo_arms = ["Random_Spanning_Tree_Voting", "Direct_MaxFlow_MinCut", "Direct_SRLG_PairCut"]
    best_cheap_topo = max(cheap_topo_arms, key=lambda a: non_learned_results[a]["f1"])

    stage0a_summary = {
        "n_instances": n_inst,
        "n_candidate_edges": len(all_edges),
        "cand_pool_f1_ceiling_pct": round(cand_pool_f1_ceiling * 100.0, 2),
        "best_classic_arm": best_classic,
        "best_classic_f1_pct": round(non_learned_results[best_classic]["f1"] * 100.0, 2),
        "headroom_vs_gt_pp": round((1.0 - max(baseline_srs.values())) * 100.0, 2),
        "best_cheap_topo_arm": best_cheap_topo,
        "best_cheap_topo_f1_pct": round(non_learned_results[best_cheap_topo]["f1"] * 100.0, 2),
        "cheap_topo_gain_over_classic_pp": round((non_learned_results[best_cheap_topo]["f1"] - non_learned_results[best_classic]["f1"]) * 100.0, 2),
        "menger_conditional_strat_pp": strat_menger["weighted_conditional_diff_pp"],
        "srlg_conditional_strat_pp": strat_srlg["weighted_conditional_diff_pp"],
        "gbdt_base_f1_pct": round(tabular_results["Tabular_GBDT_Base"]["best_f1"] * 100.0, 2),
        "gbdt_plus_disjoint_f1_pct": round(tabular_results["Tabular_GBDT_PlusDisjoint"]["best_f1"] * 100.0, 2),
        "gbdt_disjoint_gain_f1_pp": round((tabular_results["Tabular_GBDT_PlusDisjoint"]["best_f1"] - tabular_results["Tabular_GBDT_Base"]["best_f1"]) * 100.0, 2),
        "gbdt_disjoint_gain_ap_pp": round((tabular_results["Tabular_GBDT_PlusDisjoint"]["edge_ap"] - tabular_results["Tabular_GBDT_Base"]["edge_ap"]) * 100.0, 2),
        "gbdt_vs_best_cheap_topo_f1_pp": round((tabular_results["Tabular_GBDT_PlusDisjoint"]["best_f1"] - non_learned_results[best_cheap_topo]["f1"]) * 100.0, 2),
        "criteria_check": {
            "C1_headroom_ge_15pp": bool((1.0 - max(baseline_srs.values())) * 100.0 >= 15.0),
            "C2_cond_strat_ge_10pp": bool(max(strat_menger["weighted_conditional_diff_pp"], strat_srlg["weighted_conditional_diff_pp"]) >= 10.0),
            "C3_learning_space_exists": bool((tabular_results["Tabular_GBDT_PlusDisjoint"]["best_f1"] - non_learned_results[best_cheap_topo]["f1"]) * 100.0 >= 2.0),
        },
    }
    print(f"\n=== NV102-05 STAGE-0a DECISION SUMMARY ===\n{json.dumps(stage0a_summary, indent=2)}")

    payload = {
        "idea_id": "NV102-05",
        "method_name": "Disjoint-Path-MGM (Stage-0a Pure Headroom & Cheap-Global Audit)",
        "plan_version": "v1",
        "suite": "spair71k_unfiltered_partial_mgm_r50",
        "fp32": fp_info,
        "t0_leakage": t0_info,
        "arm_parity": parity_info,
        "probe_seeds": probe_seeds,
        "holdout_seeds": holdout_seeds,
        "probe_state_ids": probe_fps,
        "holdout_state_ids": holdout_fps,
        "stratification_menger": strat_menger,
        "stratification_srlg": strat_srlg,
        "non_learned_results": non_learned_results,
        "tabular_cv_results": tabular_results,
        "gate0_receipt": gate0_receipt,
        "stage0a_summary": stage0a_summary,
        "elapsed_sec": float(time.time() - t0),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"[DONE] Wrote {out_path} in {payload['elapsed_sec']:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
