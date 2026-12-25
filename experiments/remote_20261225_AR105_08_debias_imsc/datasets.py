#!/usr/bin/env python3
"""Public real multi-view dataset loaders (complete & real naturally incomplete)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
from scipy.fft import dctn


DATA_ROOT = Path("/root/qll/ar-exp/AR105-08")


def _to_dense_f32(arr: Any) -> np.ndarray:
    if sp.issparse(arr):
        arr = arr.toarray()
    return np.asarray(arr, dtype=np.float32)


def _remap_labels(y: np.ndarray) -> np.ndarray:
    y_flat = np.asarray(y).ravel()
    uniq = np.unique(y_flat)
    mapping = {v: i for i, v in enumerate(uniq)}
    return np.array([mapping[v] for v in y_flat], dtype=np.int64)


def load_complete_dataset(name: str, root: Path = DATA_ROOT) -> dict[str, Any]:
    """Load a real public complete multi-view benchmark (full n, zero subsampling)."""
    mv_dir = root / "refs" / "Multi-view-datasets"

    if name == "Handwritten-6V":
        m = sio.loadmat(mv_dir / "Handwritten.mat")
        views = [_to_dense_f32(m["X"].flat[v]) for v in range(max(m["X"].shape))]
        y = _remap_labels(m["y"])
        return {"name": name, "views": views, "y": y, "K": len(np.unique(y)), "is_text": False}

    if name == "Optdigits-4V":
        # Official UCI optdigits.tra (n=3823, 8x8 pixel grids, K=10) -> 4 canonical visual views:
        # V0: raw 64px intensity; V1: 2x2 spatial block mean+max (32d);
        # V2: horizontal/vertical gradients (112d); V3: 2D-DCT spectral coefficients (64d).
        df = pd.read_csv(root / "data" / "uci_optdigits" / "optdigits.tra", header=None)
        raw = df.iloc[:, :64].to_numpy(dtype=np.float32)
        y = _remap_labels(df.iloc[:, 64].to_numpy())
        imgs = raw.reshape(-1, 8, 8)
        v0 = raw
        blk = imgs.reshape(-1, 4, 2, 4, 2)
        v1 = np.concatenate([blk.mean(axis=(2, 4)).reshape(-1, 16), blk.max(axis=(2, 4)).reshape(-1, 16)], axis=1)
        gx = np.diff(imgs, axis=2).reshape(-1, 56)
        gy = np.diff(imgs, axis=1).reshape(-1, 56)
        v2 = np.concatenate([gx, gy], axis=1)
        v3 = dctn(imgs, axes=(1, 2), norm="ortho").reshape(-1, 64).astype(np.float32)
        return {"name": name, "views": [v0, v1, v2, v3], "y": y, "K": len(np.unique(y)), "is_text": False}

    if name == "ImageSeg-3V":
        # Official UCI Image Segmentation (segmentation.data + segmentation.test, n=2310, K=7)
        # Natural 3-view partition of the 19 UCI attributes:
        # V0: region geometry & edge contrast (cols 0..8, 9d);
        # V1: RGB & intensity channel features (cols 9..15, 7d);
        # V2: HSV perceptual color features (cols 16..18, 3d).
        rows = []
        for fname in ("segmentation.data", "segmentation.test"):
            p = root / "data" / "uci_segment" / fname
            df_part = pd.read_csv(p, skiprows=5, header=None)
            rows.append(df_part)
        df = pd.concat(rows, ignore_index=True)
        y = _remap_labels(df.iloc[:, 0].to_numpy())
        X = df.iloc[:, 1:].to_numpy(dtype=np.float32)
        views = [X[:, 0:9], X[:, 9:16], X[:, 16:19]]
        return {"name": name, "views": views, "y": y, "K": len(np.unique(y)), "is_text": False}

    if name == "Caltech101-7":
        m = sio.loadmat(mv_dir / "Caltech101-7.mat")
        views = [_to_dense_f32(m["X"].flat[v]) for v in range(max(m["X"].shape))]
        y = _remap_labels(m["y"])
        return {"name": name, "views": views, "y": y, "K": len(np.unique(y)), "is_text": False}

    if name == "OutdoorScene-4V":
        m = sio.loadmat(mv_dir / "OutdoorScene.mat")
        views = [_to_dense_f32(m["X"].flat[v]) for v in range(max(m["X"].shape))]
        y = _remap_labels(m["y"])
        return {"name": name, "views": views, "y": y, "K": len(np.unique(y)), "is_text": False}

    if name == "BBCSport-2V":
        m = sio.loadmat(mv_dir / "BBCSport.mat")
        views = [_to_dense_f32(m["X"].flat[v]) for v in range(max(m["X"].shape))]
        y = _remap_labels(m["y"])
        return {"name": name, "views": views, "y": y, "K": len(np.unique(y)), "is_text": True}

    if name == "Reuters-1500":
        m = sio.loadmat(mv_dir / "Reuters-1500.mat")
        views = [_to_dense_f32(m["X"].flat[v]) for v in range(max(m["X"].shape))]
        y = _remap_labels(m["y"])
        return {"name": name, "views": views, "y": y, "K": len(np.unique(y)), "is_text": True}

    if name == "Wikipedia-2V":
        m = sio.loadmat(mv_dir / "Wikipedia.mat")
        views = [_to_dense_f32(m["X"].flat[v]) for v in range(max(m["X"].shape))]
        y = _remap_labels(m["y"])
        return {"name": name, "views": views, "y": y, "K": len(np.unique(y)), "is_text": False}

    raise ValueError(f"Unknown complete dataset: {name}")


def load_real_incomplete_dataset(name: str, root: Path = DATA_ROOT) -> dict[str, Any]:
    """Load real-world naturally incomplete public multi-view datasets (ZERO synthetic masking)."""
    pic_dir = root / "refs" / "pic" / "Dataset"
    mat_map = {
        "3Sources-Natural": "3sourceIncomplete.mat",
        "BBC-Natural": "bbcIncomplete.mat",
        "BBCSport-Natural": "bbcsportIncomplete.mat",
    }
    if name in mat_map:
        m = sio.loadmat(pic_dir / mat_map[name])
        data = m["data"]
        idx = m["index"]
        tl = m["truelabel"]
        V = max(data.shape)
        y = _remap_labels(tl.flat[0])
        n = len(y)
        M = np.zeros((n, V), dtype=bool)
        views = []
        for v in range(V):
            Xv = _to_dense_f32(data.flat[v])
            # Stored as (d_v, n) in PIC mats -> transpose to (n, d_v)
            if Xv.shape[1] == n and Xv.shape[0] != n:
                Xv = Xv.T
            iv = np.asarray(idx.flat[v]).ravel().astype(int) - 1
            M[iv, v] = True
            views.append(Xv)
        return {
            "name": name,
            "views": views,
            "M": M,
            "y": y,
            "K": len(np.unique(y)),
            "is_text": True,
        }

    if name == "UCI-Heart-4Hospital":
        # Real multi-hospital clinical cohort missingness (Cleveland, Hungarian, Switzerland, VA)
        cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
        dfs = []
        for h in ("cleveland", "hungarian", "switzerland", "va"):
            df_h = pd.read_csv(root / "data" / "uci_heart" / f"processed.{h}.data", names=cols, na_values="?")
            df_h["hospital"] = h
            dfs.append(df_h)
        df = pd.concat(dfs, ignore_index=True)
        # Binary heart disease diagnosis (0 vs >0)
        y = (df["num"].to_numpy() > 0).astype(np.int64)
        # 4 clinical modality views with genuine hospital-level missingness:
        # V0: Demographics & symptoms (age, sex, cp) - always observed
        # V1: Rest vitals & lab panel (trestbps, chol, fbs, restecg)
        # V2: Exercise stress test (thalach, exang, oldpeak, slope)
        # V3: Invasive fluoroscopy & thallium scintigraphy (ca, thal) - heavily missing outside Cleveland!
        view_cols = [
            ["age", "sex", "cp"],
            ["trestbps", "chol", "fbs", "restecg"],
            ["thalach", "exang", "oldpeak", "slope"],
            ["ca", "thal"],
        ]
        n = len(df)
        V = len(view_cols)
        M = np.zeros((n, V), dtype=bool)
        views = []
        for v, vc in enumerate(view_cols):
            sub = df[vc].to_numpy(dtype=np.float32)
            # View observed iff all measurements in that clinical modality panel are present
            obs = ~np.isnan(sub).any(axis=1)
            M[:, v] = obs
            sub_filled = np.nan_to_num(sub, nan=0.0)
            views.append(sub_filled)
        # Ensure every patient has >=1 observed view (V0 is complete)
        valid = M.any(axis=1)
        return {
            "name": name,
            "views": [v[valid] for v in views],
            "M": M[valid],
            "y": y[valid],
            "K": 2,
            "is_text": False,
            "hospitals": df["hospital"].to_numpy()[valid].tolist(),
        }

    raise ValueError(f"Unknown real incomplete dataset: {name}")
