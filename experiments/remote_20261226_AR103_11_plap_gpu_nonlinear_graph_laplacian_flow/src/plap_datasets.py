"""Dataset loaders for AR103-11 (pLap-GPU) Phase 0 K1-K5 benchmarks.

Real benchmark graphs:
  1. USpowerGrid (SuiteSparse/Pajek, 4,941 vertices, 6,594 undirected edges)
  2. MNIST-10NN (70,000 real MNIST digits, symmetric 10-NN Gaussian manifold graph)
  3. com-Youtube (SNAP, 1,134,890 vertices, 2,987,624 undirected edges)
"""

from __future__ import annotations

import gzip
import io
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import scipy.io
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import torch


def _extract_lcc_undirected(
    n: int, u: np.ndarray, v: np.ndarray, w: np.ndarray
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalize undirected simple graph and extract largest connected component."""
    mask = u != v
    u = u[mask].astype(np.int32)
    v = v[mask].astype(np.int32)
    w = w[mask].astype(np.float64)

    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    # Deduplicate undirected edges by taking max/sum (symmetric graph weights)
    A = sp.coo_matrix((w, (lo, hi)), shape=(n, n)).tocsr()
    A.sum_duplicates()
    A_sym = A + A.T
    n_comp, labels = csgraph.connected_components(A_sym, directed=False)
    if n_comp > 1:
        counts = np.bincount(labels)
        lcc_id = int(np.argmax(counts))
        keep = np.where(labels == lcc_id)[0]
        A_upper = sp.triu(A_sym[keep][:, keep], k=1).tocoo()
        n_lcc = len(keep)
    else:
        keep = np.arange(n, dtype=np.int32)
        A_upper = sp.triu(A_sym, k=1).tocoo()
        n_lcc = n

    # Canonical CSR-sorted undirected edges (u < v)
    eu = A_upper.row.astype(np.int32)
    ev = A_upper.col.astype(np.int32)
    ew = A_upper.data.astype(np.float64)
    # Ensure strictly positive weights
    ew = np.maximum(ew, 1e-12)
    return n_lcc, eu, ev, ew, keep.astype(np.int32)


def load_uspowergrid(data_dir: Path) -> Dict:
    mtx_path = data_dir / "USpowerGrid" / "USpowerGrid.mtx"
    if not mtx_path.exists():
        raise FileNotFoundError(f"USpowerGrid.mtx not found at {mtx_path}")
    M = scipy.io.mmread(str(mtx_path)).tocoo()
    n = int(M.shape[0])
    w = np.ones(len(M.row), dtype=np.float64)
    n_lcc, eu, ev, ew, _ = _extract_lcc_undirected(n, M.row, M.col, w)
    # Deterministic heterogeneous positive weights [0.5, 2.0] for generic non-unit check or unit=1.0
    # Use exact unit weights as standard SuiteSparse USpowerGrid
    ew = np.ones_like(ew)
    return {
        "name": "USpowerGrid",
        "n": n_lcc,
        "m": int(len(eu)),
        "u": eu,
        "v": ev,
        "w": ew,
        "labels": None,
    }


def _load_mnist_raw_arrays(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load all 70,000 real MNIST images and labels from local cache or data_dir."""
    # 1. Check local torchvision IDX cache if present
    for base in [data_dir, Path("/root/autodl-tmp/ar105_data")]:
        tv_raw = base / "MNIST" / "raw"
        if (tv_raw / "train-images-idx3-ubyte").exists():
            def read_idx_img(p: Path) -> np.ndarray:
                raw = p.read_bytes()
                n_img = int.from_bytes(raw[4:8], "big")
                return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(n_img, 784).astype(np.float32) / 255.0

            def read_idx_lbl(p: Path) -> np.ndarray:
                raw = p.read_bytes()
                return np.frombuffer(raw, dtype=np.uint8, offset=8).astype(np.int32)

            X_tr = read_idx_img(tv_raw / "train-images-idx3-ubyte")
            y_tr = read_idx_lbl(tv_raw / "train-labels-idx1-ubyte")
            X_te = read_idx_img(tv_raw / "t10k-images-idx3-ubyte")
            y_te = read_idx_lbl(tv_raw / "t10k-labels-idx1-ubyte")
            return np.vstack([X_tr, X_te]), np.concatenate([y_tr, y_te])

    # 2. Parquet files in data_dir or /root/autodl-tmp/ar105_data
    import pyarrow.parquet as pq
    from PIL import Image

    pq_dir = data_dir if (data_dir / "mnist_train.parquet").exists() else Path("/root/autodl-tmp/ar105_data")
    Xs, ys = [], []
    for fname in ["mnist_train.parquet", "mnist_test.parquet"]:
        t = pq.read_table(pq_dir / fname)
        imgs = t["image"].to_pylist()
        lbls = t["label"].to_numpy()
        arr = np.empty((len(imgs), 784), dtype=np.float32)
        for i, item in enumerate(imgs):
            b = item["bytes"] if isinstance(item, dict) else item
            im = Image.open(io.BytesIO(b)).convert("L")
            arr[i] = np.asarray(im, dtype=np.float32).reshape(-1) / 255.0
        Xs.append(arr)
        ys.append(lbls.astype(np.int32))
    return np.vstack(Xs), np.concatenate(ys)


def load_mnist_10nn(data_dir: Path, k: int = 10) -> Dict:
    cache_path = data_dir / f"mnist_{k}nn_lcc.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        return {
            "name": f"MNIST-{k}NN",
            "n": int(d["n"]),
            "m": int(len(d["u"])),
            "u": d["u"].astype(np.int32),
            "v": d["v"].astype(np.int32),
            "w": d["w"].astype(np.float64),
            "labels": d["labels"].astype(np.int32),
        }

    t0 = time.perf_counter()
    X_np, y_np = _load_mnist_raw_arrays(data_dir)
    n = X_np.shape[0]
    # Build exact 10-NN on GPU in strict FP32 (allow_tf32=False) in ~1.5s
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    X = torch.from_numpy(X_np).to(device=device, dtype=torch.float32)
    X_sq = (X * X).sum(dim=1)

    knn_idx = np.empty((n, k), dtype=np.int32)
    knn_dist = np.empty((n, k), dtype=np.float32)
    chunk = 2000
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            # squared Euclidean distance
            d2 = X_sq[s:e, None] + X_sq[None, :] - 2.0 * (X[s:e] @ X.T)
            d2.clamp_(min=0.0)
            vals, inds = torch.topk(d2, k=k + 1, dim=1, largest=False, sorted=True)
            # drop self (index 0)
            knn_idx[s:e] = inds[:, 1:].cpu().numpy().astype(np.int32)
            knn_dist[s:e] = torch.sqrt(vals[:, 1:]).cpu().numpy().astype(np.float32)

    del X, X_sq
    torch.cuda.empty_cache()

    # Standard GraphLearning / Calder self-tuning Gaussian kernel:
    # w_ij = exp(-4 * ||x_i - x_j||^2 / d_k(x_i)^2), symmetrized as (W + W^T)/2
    sigma = np.maximum(knn_dist[:, -1:], 1e-6)
    w_dir = np.exp(-4.0 * (knn_dist / sigma) ** 2).astype(np.float64)
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = knn_idx.reshape(-1)
    vals = w_dir.reshape(-1)

    W = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    W = 0.5 * (W + W.T)
    W_upper = sp.triu(W, k=1).tocoo()
    n_lcc, eu, ev, ew, keep = _extract_lcc_undirected(n, W_upper.row, W_upper.col, W_upper.data)
    y_lcc = y_np[keep].astype(np.int32)

    np.savez(cache_path, n=n_lcc, u=eu, v=ev, w=ew, labels=y_lcc)
    print(f"[MNIST-{k}NN] Built & cached LCC n={n_lcc}, m={len(eu)} in {time.perf_counter()-t0:.2f}s", flush=True)
    return {
        "name": f"MNIST-{k}NN",
        "n": n_lcc,
        "m": int(len(eu)),
        "u": eu,
        "v": ev,
        "w": ew,
        "labels": y_lcc,
    }


def load_com_youtube(data_dir: Path) -> Dict:
    cache_path = data_dir / "com_youtube_lcc.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        return {
            "name": "com-Youtube",
            "n": int(d["n"]),
            "m": int(len(d["u"])),
            "u": d["u"].astype(np.int32),
            "v": d["v"].astype(np.int32),
            "w": d["w"].astype(np.float64),
            "labels": None,
        }

    gz_path = data_dir / "com-youtube.ungraph.txt.gz"
    if not gz_path.exists():
        raise FileNotFoundError(f"com-youtube.ungraph.txt.gz not found at {gz_path}")

    t0 = time.perf_counter()
    us, vs = [], []
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.split()
            if len(parts) >= 2:
                us.append(int(parts[0]))
                vs.append(int(parts[1]))
    u_raw = np.array(us, dtype=np.int64)
    v_raw = np.array(vs, dtype=np.int64)
    # Remap sparse SNAP IDs to contiguous [0, n)
    uniq = np.unique(np.concatenate([u_raw, v_raw]))
    u_idx = np.searchsorted(uniq, u_raw).astype(np.int32)
    v_idx = np.searchsorted(uniq, v_raw).astype(np.int32)
    n = int(len(uniq))
    w = np.ones(len(u_idx), dtype=np.float64)
    n_lcc, eu, ev, ew, _ = _extract_lcc_undirected(n, u_idx, v_idx, w)
    ew = np.ones_like(ew)
    np.savez(cache_path, n=n_lcc, u=eu, v=ev, w=ew)
    print(f"[com-Youtube] Parsed & cached LCC n={n_lcc}, m={len(eu)} in {time.perf_counter()-t0:.2f}s", flush=True)
    return {
        "name": "com-Youtube",
        "n": n_lcc,
        "m": int(len(eu)),
        "u": eu,
        "v": ev,
        "w": ew,
        "labels": None,
    }


def load_roadnet_ca(data_dir: Path) -> Dict:
    """Load real SNAP roadNet-CA LCC (n=1,957,027, m=2,760,388, diameter=849, high-diameter irregular graph)."""
    cache_path = data_dir / "roadnet_ca_lcc.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        return {
            "name": "roadNet-CA",
            "n": int(d["n"]),
            "m": int(len(d["u"])),
            "u": d["u"].astype(np.int32),
            "v": d["v"].astype(np.int32),
            "w": d["w"].astype(np.float64),
            "labels": None,
        }

    gz_path = data_dir / "roadNet-CA.txt.gz"
    if not gz_path.exists():
        raise FileNotFoundError(f"roadNet-CA.txt.gz not found at {gz_path}")

    t0 = time.perf_counter()
    us, vs = [], []
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.split()
            if len(parts) >= 2:
                us.append(int(parts[0]))
                vs.append(int(parts[1]))
    u_raw = np.array(us, dtype=np.int64)
    v_raw = np.array(vs, dtype=np.int64)
    uniq = np.unique(np.concatenate([u_raw, v_raw]))
    u_idx = np.searchsorted(uniq, u_raw).astype(np.int32)
    v_idx = np.searchsorted(uniq, v_raw).astype(np.int32)
    n = int(len(uniq))
    w = np.ones(len(u_idx), dtype=np.float64)
    n_lcc, eu, ev, ew, _ = _extract_lcc_undirected(n, u_idx, v_idx, w)
    ew = np.ones_like(ew)
    np.savez(cache_path, n=n_lcc, u=eu, v=ev, w=ew)
    print(f"[roadNet-CA] Parsed & cached LCC n={n_lcc}, m={len(eu)} in {time.perf_counter()-t0:.2f}s", flush=True)
    return {
        "name": "roadNet-CA",
        "n": n_lcc,
        "m": int(len(eu)),
        "u": eu,
        "v": ev,
        "w": ew,
        "labels": None,
    }


def load_suitesparse_graph(data_dir: Path, name: str, use_physical_weights: bool = True) -> Dict:
    """Load a real SuiteSparse MatrixMarket graph (e.g. ecology2, thermal2, G3_circuit, delaunay_n22)."""
    cache_path = data_dir / f"{name.lower()}_lcc.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        return {
            "name": name,
            "n": int(d["n"]),
            "m": int(len(d["u"])),
            "u": d["u"].astype(np.int32),
            "v": d["v"].astype(np.int32),
            "w": d["w"].astype(np.float64),
            "labels": None,
        }

    mtx_path = data_dir / name / f"{name}.mtx"
    if not mtx_path.exists():
        raise FileNotFoundError(f"{name}.mtx not found at {mtx_path}")

    t0 = time.perf_counter()
    M = scipy.io.mmread(str(mtx_path)).tocoo()
    n = int(M.shape[0])
    u_raw = M.row.astype(np.int32)
    v_raw = M.col.astype(np.int32)
    off = u_raw != v_raw
    u_raw = u_raw[off]
    v_raw = v_raw[off]

    if use_physical_weights and M.data is not None and len(M.data) == len(M.row):
        vals = np.abs(M.data[off].astype(np.float64))
        pos = vals > 0.0
        u_raw, v_raw, vals = u_raw[pos], v_raw[pos], vals[pos]
        med = float(np.median(vals)) if len(vals) > 0 else 1.0
        if med > 0.0:
            vals = vals / med
        # Clip extreme numerical noise < 1e-8 * median while preserving genuine physical contrast
        w_raw = np.clip(vals, 1e-8, 1e8)
    else:
        w_raw = np.ones(len(u_raw), dtype=np.float64)

    n_lcc, eu, ev, ew, _ = _extract_lcc_undirected(n, u_raw, v_raw, w_raw)
    if not use_physical_weights:
        ew = np.ones_like(ew)
    else:
        # _extract_lcc_undirected sums A + A.T for undirected symmetry; re-normalize median to 1.0
        med2 = float(np.median(ew)) if len(ew) > 0 else 1.0
        if med2 > 0.0:
            ew = ew / med2
    np.savez(cache_path, n=n_lcc, u=eu, v=ev, w=ew)
    print(f"[{name}] Parsed & cached LCC n={n_lcc:,}, m={len(eu):,}, "
          f"w_range=[{ew.min():.2e}, {ew.max():.2e}] in {time.perf_counter()-t0:.2f}s", flush=True)
    return {
        "name": name,
        "n": n_lcc,
        "m": int(len(eu)),
        "u": eu,
        "v": ev,
        "w": ew,
        "labels": None,
    }


def load_com_livejournal(data_dir: Path) -> Dict:
    """Load real SNAP com-LiveJournal LCC (n~4.0M, m~34.7M, irregular power-law social graph)."""
    cache_path = data_dir / "com_livejournal_lcc.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        return {
            "name": "com-LiveJournal",
            "n": int(d["n"]),
            "m": int(len(d["u"])),
            "u": d["u"].astype(np.int32),
            "v": d["v"].astype(np.int32),
            "w": d["w"].astype(np.float64),
            "labels": None,
        }

    gz_path = data_dir / "com-lj.ungraph.txt.gz"
    if not gz_path.exists():
        raise FileNotFoundError(f"com-lj.ungraph.txt.gz not found at {gz_path}")

    t0 = time.perf_counter()
    chunks_u, chunks_v = [], []
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        buf = []
        for line in f:
            if not line or line[0] == "#":
                continue
            buf.append(line)
            if len(buf) >= 500_000:
                arr = np.fromstring("".join(buf), dtype=np.int64, sep=" ")
                chunks_u.append(arr[0::2])
                chunks_v.append(arr[1::2])
                buf.clear()
        if buf:
            arr = np.fromstring("".join(buf), dtype=np.int64, sep=" ")
            chunks_u.append(arr[0::2])
            chunks_v.append(arr[1::2])

    u_raw = np.concatenate(chunks_u)
    v_raw = np.concatenate(chunks_v)
    uniq = np.unique(np.concatenate([u_raw, v_raw]))
    u_idx = np.searchsorted(uniq, u_raw).astype(np.int32)
    v_idx = np.searchsorted(uniq, v_raw).astype(np.int32)
    n = int(len(uniq))
    w = np.ones(len(u_idx), dtype=np.float64)
    n_lcc, eu, ev, ew, _ = _extract_lcc_undirected(n, u_idx, v_idx, w)
    ew = np.ones_like(ew)
    np.savez(cache_path, n=n_lcc, u=eu, v=ev, w=ew)
    print(f"[com-LiveJournal] Parsed & cached LCC n={n_lcc:,}, m={len(eu):,} in {time.perf_counter()-t0:.2f}s", flush=True)
    return {
        "name": "com-LiveJournal",
        "n": n_lcc,
        "m": int(len(eu)),
        "u": eu,
        "v": ev,
        "w": ew,
        "labels": None,
    }


def make_ssl_boundary(graph: Dict, n_per_side: int = 5, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Create deterministic binary Dirichlet boundary pins g in {+1, -1}."""
    n = graph["n"]
    rng = np.random.default_rng(seed)
    is_free = np.ones(n, dtype=np.int32)
    g_vals = np.zeros(n, dtype=np.float64)

    if graph.get("labels") is not None:
        lbl = graph["labels"]
        pos_pool = np.where(lbl < 5)[0]
        neg_pool = np.where(lbl >= 5)[0]
        pos_idx = rng.choice(pos_pool, size=n_per_side, replace=False)
        neg_idx = rng.choice(neg_pool, size=n_per_side, replace=False)
    else:
        chosen = rng.choice(n, size=2 * n_per_side, replace=False)
        pos_idx = chosen[:n_per_side]
        neg_idx = chosen[n_per_side:]

    is_free[pos_idx] = 0
    is_free[neg_idx] = 0
    g_vals[pos_idx] = 1.0
    g_vals[neg_idx] = -1.0
    return is_free, g_vals


def make_flow_demand(graph: Dict, n_pairs: int = 5, seed: int = 42) -> np.ndarray:
    """Create balanced demand vector d (sum(d) == 0) for lq-network flow."""
    n = graph["n"]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n, size=2 * n_pairs, replace=False)
    d = np.zeros(n, dtype=np.float64)
    vals = rng.uniform(0.5, 1.5, size=n_pairs)
    d[chosen[:n_pairs]] = vals
    d[chosen[n_pairs:]] = -vals
    # Exact zero sum in FP64
    d[chosen[0]] -= float(np.sum(d))
    return d
