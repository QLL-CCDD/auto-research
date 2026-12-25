#!/usr/bin/env python3
"""Missingness protocol generators for AR105-08.

Includes:
- Verbatim dk23lhl/imvc-audit P1-P4 protocols (Liu et al., NeurIPS 2026, arXiv:2606.04857)
- Complete_G27 (zero missingness guard)
- Standard random MCAR (MCAR_50, MCAR_70)
- Structured non-uniform protocols:
    Unbalanced_Views, Cohort_Block, Cohort_Block_Heavy (varying C_ij=0 hole rate),
    Hetero_Cohort (cohort blocks + heterogeneous dense-RBF vs sparse-kNN densities),
    Class_Corr_MNAR & Class_Corr_MNAR_PureNoise (MNAR shortcut-leakage dualism audit).
"""
from __future__ import annotations

import numpy as np


def _imvc_audit_p1(n: int, V: int, r: float, rng: np.random.Generator) -> np.ndarray:
    mask = np.ones((n, V), dtype=bool)
    m = int(round(n * r))
    if m == 0:
        return mask
    selected = rng.choice(n, size=m, replace=False)
    deleted = rng.integers(0, V, size=m)
    mask[selected, deleted] = False
    return mask


def _imvc_audit_p2(n: int, V: int, r: float, rng: np.random.Generator) -> np.ndarray:
    q = r / (V - 1)
    mask = rng.random((n, V)) >= q
    protected = rng.integers(0, V, size=n)
    mask[np.arange(n), protected] = True
    return mask


def _imvc_audit_p3(n: int, V: int, r: float, rng: np.random.Generator) -> np.ndarray:
    mask = rng.random((n, V)) >= r
    all_missing = np.where(mask.sum(axis=1) == 0)[0]
    if len(all_missing) > 0:
        keep = rng.integers(0, V, size=len(all_missing))
        mask[all_missing, keep] = True
    return mask


def _imvc_audit_p4(n: int, V: int, r: float, rng: np.random.Generator) -> np.ndarray:
    total_missing = min(int(round(n * V * r)), n * (V - 1))
    if total_missing == 0:
        return np.ones((n, V), dtype=bool)
    protected = rng.integers(0, V, size=n)
    sample_idx = np.repeat(np.arange(n), V)
    view_idx = np.tile(np.arange(V), n)
    unprotected = view_idx != np.repeat(protected, V)
    cand_s = sample_idx[unprotected]
    cand_v = view_idx[unprotected]
    perm = rng.permutation(len(cand_s))[:total_missing]
    mask = np.ones((n, V), dtype=bool)
    mask[cand_s[perm], cand_v[perm]] = False
    return mask


def _ensure_at_least_one_view(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    V = mask.shape[1]
    empty = np.where(mask.sum(axis=1) == 0)[0]
    if empty.size > 0:
        keep = rng.integers(0, V, size=empty.size)
        mask[empty, keep] = True
    return mask


def generate_protocol(
    protocol: str,
    n: int,
    V: int,
    y_true: np.ndarray,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Return (M: bool[n, V], view_modes: list[str]).

    Note: y_true is ONLY used when generating the Class_Corr_MNAR / Class_Corr_MNAR_PureNoise
    synthetic MNAR missingness scenario (never passed to any clustering algorithm or MSHI).
    """
    rng = np.random.default_rng(int(seed))
    view_modes = ["knn"] * V

    if protocol == "Complete_G27":
        return np.ones((n, V), dtype=bool), view_modes

    if protocol == "imvc_P1_r50":
        return _imvc_audit_p1(n, V, 0.5, rng), view_modes
    if protocol == "imvc_P2_r50":
        return _imvc_audit_p2(n, V, 0.5, rng), view_modes
    if protocol == "imvc_P3_r50":
        return _imvc_audit_p3(n, V, 0.5, rng), view_modes
    if protocol == "imvc_P4_r50":
        return _imvc_audit_p4(n, V, 0.5, rng), view_modes

    if protocol == "MCAR_50":
        return _imvc_audit_p3(n, V, 0.50, rng), view_modes
    if protocol == "MCAR_70":
        return _imvc_audit_p3(n, V, 0.70, rng), view_modes

    if protocol == "Unbalanced_Views":
        # Steeply unbalanced view observation rates across views (0.95 down to 0.25)
        rates = np.linspace(0.95, 0.25, V)
        mask = rng.random((n, V)) < rates[None, :]
        return _ensure_at_least_one_view(mask, rng), view_modes

    if protocol in ("Cohort_Block", "Cohort_Block_Heavy", "Hetero_Cohort"):
        # Orthogonal multi-cohort missingness with true C_ij=0 structural zero holes.
        # Cohort assignment is strictly uniform random and independent of y_true.
        bridge_frac = 0.20 if protocol == "Cohort_Block" else (0.10 if protocol == "Cohort_Block_Heavy" else 0.15)
        perm = rng.permutation(n)
        n_bridge = max(10, int(round(n * bridge_frac)))
        bridge_idx = perm[:n_bridge]
        rest = perm[n_bridge:]

        mask = np.zeros((n, V), dtype=bool)
        mask[bridge_idx, :] = True

        if V == 2:
            # 2 disjoint cohorts + bridge
            half = len(rest) // 2
            mask[rest[:half], 0] = True
            mask[rest[half:], 1] = True
        elif protocol == "Cohort_Block_Heavy" and V >= 3:
            # 3 disjoint view cohorts + small 10% bridge -> ~45-55% C_ij=0 hole rate!
            splits = np.array_split(rest, 3)
            v_groups = np.array_split(np.arange(V), 3)
            for grp_idx, vg in zip(splits, v_groups):
                mask[np.ix_(grp_idx, vg)] = True
        else:
            # 2 disjoint view halves + bridge -> ~30-38% C_ij=0 hole rate
            half = len(rest) // 2
            v_mid = max(1, V // 2)
            mask[rest[:half], :v_mid] = True
            mask[rest[half:], v_mid:] = True

        if protocol == "Hetero_Cohort":
            # Heterogeneous dense-RBF vs sparse-kNN view densities across cohorts!
            v_mid = max(1, V // 2)
            view_modes = ["rbf" if v < v_mid else "knn" for v in range(V)]
        return _ensure_at_least_one_view(mask, rng), view_modes

    if protocol in ("Class_Corr_MNAR", "Class_Corr_MNAR_PureNoise"):
        # Class-correlated MNAR: each class preferentially observes a class-linked view block
        classes = np.unique(y_true)
        c_to_idx = {c: i for i, c in enumerate(classes)}
        mask = np.zeros((n, V), dtype=bool)
        for i in range(n):
            ci = c_to_idx[y_true[i]]
            fav_v = ci % V
            probs = np.full(V, 0.25, dtype=np.float64)
            probs[fav_v] = 0.92
            if V >= 4:
                probs[(fav_v + 1) % V] = 0.85
            mask[i] = rng.random(V) < probs
        return _ensure_at_least_one_view(mask, rng), view_modes

    raise ValueError(f"Unknown protocol: {protocol}")
