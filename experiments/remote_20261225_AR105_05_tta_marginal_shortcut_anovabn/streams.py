"""Marginal-Controlled TTA Stream Generators for AR105-05.

Implements the 4 canonical evaluation streams + Step-1 cold-start indices:
  1. iid_uniform       : seeded uniform shuffle of all N samples (standard TTA benchmark)
  2. dirichlet_0p1     : correlated Dirichlet(0.1) stream (globally all C classes)
  3. partial_class_30  : persistent partial-class stream (only 30% of classes EVER appear)
  4. one_class_sorted  : class-sorted stream (pure 1-class batches except class boundaries)

All stream index sequences are strictly deterministic given (labels, num_classes, seed).
"""
from __future__ import annotations

import numpy as np


def make_iid_uniform_indices(labels: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) + 10_000)
    idx = np.arange(len(labels), dtype=np.int64)
    rng.shuffle(idx)
    return idx


def make_dirichlet_indices(
    labels: np.ndarray,
    num_classes: int,
    seed: int,
    delta: float = 0.1,
    num_slots: int = 10,
) -> np.ndarray:
    """Standard correlated Dirichlet stream matching mariodoebler/test-time-adaptation."""
    rng = np.random.default_rng(int(seed) + 20_000)
    n_total = len(labels)
    class_indices = [np.where(labels == c)[0].copy() for c in range(num_classes)]
    for arr in class_indices:
        rng.shuffle(arr)

    # Allocate each class across `num_slots` temporal chunks via Dir(delta)
    slots: list[list[int]] = [[] for _ in range(num_slots)]
    for c in range(num_classes):
        idx_c = class_indices[c]
        if len(idx_c) == 0:
            continue
        props = rng.dirichlet(np.full(num_slots, float(delta), dtype=np.float64))
        counts = rng.multinomial(len(idx_c), props)
        pos = 0
        for s_i, cnt in enumerate(counts):
            if cnt > 0:
                slots[s_i].extend(idx_c[pos : pos + cnt].tolist())
                pos += cnt

    out: list[int] = []
    for s_i in range(num_slots):
        arr = np.array(slots[s_i], dtype=np.int64)
        rng.shuffle(arr)
        out.extend(arr.tolist())
    res = np.array(out, dtype=np.int64)
    assert len(res) == n_total and len(np.unique(res)) == n_total
    return res


def make_partial_class_indices(
    labels: np.ndarray,
    num_classes: int,
    seed: int,
    frac: float = 0.30,
) -> tuple[np.ndarray, list[int]]:
    """Persistent Partial-Class stream: only `round(frac * C)` classes ever appear."""
    rng = np.random.default_rng(int(seed) + 30_000)
    k = max(2, int(round(num_classes * frac)))
    chosen = sorted(rng.choice(num_classes, size=k, replace=False).tolist())
    mask = np.isin(labels, chosen)
    idx = np.where(mask)[0].astype(np.int64)
    rng.shuffle(idx)
    return idx, chosen


def make_one_class_sorted_indices(
    labels: np.ndarray,
    num_classes: int,
    seed: int,
) -> np.ndarray:
    """Class-sorted stream with seeded class order and seeded within-class shuffle."""
    rng = np.random.default_rng(int(seed) + 40_000)
    class_order = np.arange(num_classes, dtype=np.int64)
    rng.shuffle(class_order)
    out: list[np.ndarray] = []
    for c in class_order:
        idx_c = np.where(labels == c)[0].astype(np.int64)
        rng.shuffle(idx_c)
        out.append(idx_c)
    res = np.concatenate(out, axis=0)
    assert len(res) == len(labels) and len(np.unique(res)) == len(labels)
    return res


def build_all_streams(
    labels: np.ndarray,
    num_classes: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    partial_idx, partial_classes = make_partial_class_indices(
        labels, num_classes, seed=seed, frac=0.30
    )
    streams = {
        "iid_uniform": make_iid_uniform_indices(labels, seed=seed),
        "dirichlet_0p1": make_dirichlet_indices(labels, num_classes, seed=seed, delta=0.1),
        "partial_class_30": partial_idx,
        "one_class_sorted": make_one_class_sorted_indices(labels, num_classes, seed=seed),
    }
    meta = {
        "seed": int(seed),
        "num_classes": int(num_classes),
        "partial_classes": partial_classes,
        "stream_lengths": {k: int(len(v)) for k, v in streams.items()},
    }
    return streams, meta
