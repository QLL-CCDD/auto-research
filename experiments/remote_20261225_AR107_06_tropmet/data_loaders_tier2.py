"""
Tier-2 Confirm Cross-Domain Real Public Benchmark Loaders (AR107-06 TropMET)
============================================================================
100% authentic public datasets cached under /home/ma-user/qll/ar-exp/AR107-06/data/:
  1. Entity Resolution CC-LP (n_hubs=0 pure organic):
     - matchbench/DBLP-Scholar (real bibliographic records, TF-IDF + mutual-kNN)
     - matchbench/Amazon-Google (real e-commerce products, full 4,589 or seeded 4,096)
  2. Image Segmentation Superpixel CC-LP (n_hubs=0 pure organic):
     - aseeransari/BSDS (BSDS500 real natural images -> SLIC superpixels + region-adjacency graph)
  3. Single-Cell Non-Euclidean Metric Repair (n_hubs=0 pure organic):
     - databio/10x-pbmc-5k (real 10x Genomics PBMC single-cell counts -> Bray-Curtis / JS)
"""

from __future__ import annotations

import csv
import os
from typing import Dict, Tuple

import numpy as np
import torch
from skimage.color import rgb2lab
from skimage.segmentation import slic
from sklearn.feature_extraction.text import TfidfVectorizer

from data_loaders_tropmet import (
    DATA_ROOT,
    _gpu_bray_curtis_matrix,
    _gpu_jensen_shannon_div_matrix,
    load_real_cclp_from_features,
)
from tropmet_core import ProblemData, sym_mat_to_vec


def _read_er_texts(folder: str) -> Tuple[list[str], list[str], list[Tuple[int, int, int]]]:
    def _load_table(path: str) -> list[str]:
        rows = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            cols = [c for c in (reader.fieldnames or []) if c.lower() != "id"]
            for row in reader:
                txt = " ".join(str(row.get(c, "") or "") for c in cols).strip()
                rows.append(txt if txt else "empty")
        return rows

    texts_a = _load_table(os.path.join(folder, "tableA.csv"))
    texts_b = _load_table(os.path.join(folder, "tableB.csv"))
    pairs = []
    for split in ("train.csv", "valid.csv", "test.csv"):
        p = os.path.join(folder, split)
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    la = int(row["ltable_id"])
                    rb = int(row["rtable_id"])
                    lbl = int(row["label"])
                    pairs.append((la, rb, lbl))
                except Exception:
                    continue
    return texts_a, texts_b, pairs


def load_er_cclp_instance(
    dataset: str,  # "dblp_scholar" | "amazon_google"
    n: int = 4096,
    seed: int = 101,
    device: str = "cuda",
) -> Tuple[ProblemData, Dict[str, object]]:
    """
    Pure-organic (n_hubs=0) Entity Resolution dense weighted CC-LP instance.
    100% unsupervised char+word TF-IDF cosine + mutual top-kNN affinities (zero label leakage).
    """
    sub = "er_dblp" if dataset == "dblp_scholar" else "er_amz"
    folder = os.path.join(DATA_ROOT, sub)
    texts_a, texts_b, _ = _read_er_texts(folder)
    all_texts = texts_a + texts_b
    rng = np.random.default_rng(seed)
    n_use = min(n, len(all_texts))
    if n_use < len(all_texts):
        # Always sample balanced real records from tableA and tableB
        n_a = min(len(texts_a), n_use // 2)
        n_b = n_use - n_a
        idx_a = rng.choice(len(texts_a), size=n_a, replace=False)
        idx_b = rng.choice(len(texts_b), size=n_b, replace=False) + len(texts_a)
        idx = np.sort(np.concatenate([idx_a, idx_b]))
        sel_texts = [all_texts[i] for i in idx]
    else:
        sel_texts = all_texts

    vec = TfidfVectorizer(
        max_features=384, analyzer="word", ngram_range=(1, 2),
        sublinear_tf=True, min_df=2,
    )
    X = vec.fit_transform(sel_texts).toarray().astype(np.float32)
    # Handle any all-zero rows cleanly with tiny uniform fallback
    norms = np.linalg.norm(X, axis=1)
    zero_r = norms < 1e-8
    if zero_r.any():
        X[zero_r, 0] = 1.0

    prob, meta = load_real_cclp_from_features(
        f"{dataset.upper()}-ER-{n_use}", X, pos_quantile=0.90, knn_boost=2.5, device=device
    )
    meta["source"] = f"matchbench/{'DBLP-Scholar' if dataset == 'dblp_scholar' else 'Amazon-Google'}"
    meta["n_hubs"] = 0
    return prob, meta


def load_bsds500_superpixel_cclp(
    img_idx: int = 0,
    n_segments: int = 2800,
    device: str = "cuda",
) -> Tuple[ProblemData, Dict[str, object]]:
    """
    Pure-organic (n_hubs=0) BSDS500 real natural image superpixel CC-LP (image segmentation multicut).
    Combines Lab color + normalized spatial proximity + exact 4-neighbor superpixel RAG boundary boost.
    """
    npz_path = os.path.join(DATA_ROOT, "bsds", "bsds500_sample.npz")
    z = np.load(npz_path)
    img_rgb = z[f"img_{img_idx}"]  # [H, W, 3] uint8
    H, W, _ = img_rgb.shape

    labels = slic(img_rgb, n_segments=n_segments, compactness=12.0, start_label=0)
    n = int(labels.max()) + 1
    lab = rgb2lab(img_rgb).astype(np.float32)  # L in [0,100], a,b in [-128,128]
    lab[:, :, 0] /= 100.0
    lab[:, :, 1] /= 128.0
    lab[:, :, 2] /= 128.0

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    yy /= float(H)
    xx /= float(W)

    flat_lbl = labels.ravel()
    counts = np.bincount(flat_lbl, minlength=n).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    feats = np.zeros((n, 5), dtype=np.float32)
    for c_i in range(3):
        feats[:, c_i] = np.bincount(flat_lbl, weights=lab[:, :, c_i].ravel(), minlength=n) / counts
    feats[:, 3] = np.bincount(flat_lbl, weights=yy.ravel(), minlength=n) / counts
    feats[:, 4] = np.bincount(flat_lbl, weights=xx.ravel(), minlength=n) / counts

    # Exact region-adjacency graph (adjacent superpixels in the image)
    adj = np.zeros((n, n), dtype=np.float32)
    l_h1, l_h2 = labels[:, :-1].ravel(), labels[:, 1:].ravel()
    m_h = l_h1 != l_h2
    adj[l_h1[m_h], l_h2[m_h]] = 1.0
    adj[l_h2[m_h], l_h1[m_h]] = 1.0
    l_v1, l_v2 = labels[:-1, :].ravel(), labels[1:, :].ravel()
    m_v = l_v1 != l_v2
    adj[l_v1[m_v], l_v2[m_v]] = 1.0
    adj[l_v2[m_v], l_v1[m_v]] = 1.0
    np.fill_diagonal(adj, 0.0)

    # Dense signed affinity: color+spatial RBF similarity + non-factorized RAG boundary affinity
    ft = torch.tensor(feats, device=device, dtype=torch.float32)
    col = ft[:, :3]
    pos = ft[:, 3:5]
    d2_col = torch.cdist(col, col, p=2.0).pow(2)
    d2_pos = torch.cdist(pos, pos, p=2.0).pow(2)
    S = torch.exp(-6.0 * d2_col - 4.0 * d2_pos)
    S.fill_diagonal_(0.0)
    s_vec = sym_mat_to_vec(S)
    stride_q = max(1, s_vec.numel() // 200_000)
    tau = float(torch.quantile(s_vec[::stride_q], 0.88).item())

    adj_t = torch.tensor(adj, device=device, dtype=torch.float32)
    # Adjacent superpixels with similar color get positive merge boost; sharp boundaries get cut penalty
    adj_aff = adj_t * (2.5 * torch.exp(-10.0 * d2_col) - 0.8)
    C = (S - tau) * 4.0 + adj_aff
    C.fill_diagonal_(0.0)
    c_vec = sym_mat_to_vec(C).to(torch.float64)
    c_const = float(torch.clamp(-c_vec, min=0.0).sum().item())

    prob = ProblemData(n=n, problem_type="cclp", c=c_vec, c_const=c_const, U=1.0)
    X_norm = torch.nn.functional.normalize(ft, p=2, dim=1).cpu().numpy()
    meta = {
        "dataset": f"BSDS500-img{img_idx}-SLIC",
        "source": "aseeransari/BSDS",
        "img_idx": img_idx,
        "img_shape": [H, W],
        "n": n,
        "E": prob.E,
        "n_rag_edges": int(adj.sum() // 2),
        "pos_edge_frac": float((c_vec > 0).float().mean().item()),
        "n_hubs": 0,
        "X_feat": X_norm,
    }
    del ft, col, pos, d2_col, d2_pos, S, adj_t, adj_aff, C
    torch.cuda.empty_cache()
    return prob, meta


def load_pbmc5k_metric_repair(
    n: int = 4096,
    dissim: str = "bray_curtis",  # "bray_curtis" | "js"
    problem_type: str = "l2",     # "l2" | "l1"
    n_hubs: int = 0,
    seed: int = 101,
    device: str = "cuda",
) -> Tuple[ProblemData, Dict[str, object]]:
    """
    Pure-organic (n_hubs=0) real 10x Genomics PBMC-5k single-cell non-Euclidean Metric Repair.
    Computes genuine Bray-Curtis or unsquared Jensen-Shannon dissimilarity across real cells.
    """
    npz_path = os.path.join(DATA_ROOT, "pbmc5k", "pbmc5k_top512.npz")
    X_all = np.load(npz_path)["X"]  # [n_cells, 512] non-negative real counts
    rng = np.random.default_rng(seed)
    n_use = min(n, X_all.shape[0])
    idx = np.sort(rng.choice(X_all.shape[0], size=n_use, replace=False))
    X_sub = X_all[idx]

    # Realistic log1p-normalized library-size confidence weights
    lib = np.log1p(X_sub.sum(axis=1))
    node_w = torch.tensor(lib / max(1.0, float(np.median(lib))), device=device, dtype=torch.float32).clamp(0.4, 2.5)
    X_t = torch.tensor(np.maximum(X_sub, 0.0), device=device, dtype=torch.float32)

    if dissim == "bray_curtis":
        D = _gpu_bray_curtis_matrix(X_t)
    elif dissim == "js":
        D = _gpu_jensen_shannon_div_matrix(X_t)
    else:
        raise ValueError(dissim)

    d0 = sym_mat_to_vec(D).to(torch.float64)
    stride_m = max(1, d0.numel() // 200_000)
    med = float(torch.median(d0[::stride_m]).item())
    d0 = d0 / max(med, 1e-6)
    del D, X_t

    W_mat = torch.sqrt(node_w[:, None] * node_w[None, :]).clamp(0.3, 3.0)
    w = sym_mat_to_vec(W_mat).to(torch.float64)
    del W_mat

    if n_hubs > 0:
        hub_e = torch.tensor(rng.choice(d0.numel(), size=n_hubs, replace=False), device=device, dtype=torch.long)
        d0[hub_e] = 0.02
        w[hub_e] = 3.0

    U = float(max(20.0, 2.0 * float(d0.max().item())))
    prob = ProblemData(n=n_use, problem_type=problem_type, d0=d0, w=w, U=U)
    meta = {
        "dataset": f"10x_pbmc5k_{dissim}_{problem_type}",
        "source": "databio/10x-pbmc-5k",
        "n": n_use,
        "E": prob.E,
        "n_hubs": n_hubs,
        "d0_mean": float(d0.mean().item()),
        "d0_max": float(d0.max().item()),
    }
    torch.cuda.empty_cache()
    return prob, meta
