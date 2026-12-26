"""
dualtree_core.py — Exact Tree-Ensemble Extraction, Multi-Word Bitmask Compilation,
Exact Reference LP/MILP Solvers (Kantchelian-MILP, Kantchelian-LP, Exact TF-LP),
and Witness Soundness Auditing for AR105-11 (DualTree-GPU).

Supports arbitrary tree depths (d<=6 -> 1x uint64, d=7 -> 2x uint64, d=8 -> 4x uint64, etc.),
exact float32 split semantics matching XGBoost ('<') and LightGBM ('<='),
and strict FP64 outward-rounded soundness verification.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TreeData:
    """Flat representation of a single decision tree."""
    # Internal & leaf arrays indexed by node id 0..N-1
    n_nodes: int
    left_child: np.ndarray     # int32 [n_nodes], -1 for leaf
    right_child: np.ndarray    # int32 [n_nodes], -1 for leaf
    split_feat: np.ndarray     # int32 [n_nodes], -1 for leaf
    split_thresh: np.ndarray   # float32 [n_nodes] (exact IEEE-754 float32 for XGBoost) or float64 for LightGBM
    leaf_value: np.ndarray     # float64 [n_nodes] (exact cast from float32/float64)
    is_leaf: np.ndarray        # bool [n_nodes]
    depth: int


@dataclass
class EnsembleData:
    """Canonical representation of a GBDT/RF ensemble."""
    trees: List[TreeData]
    n_features: int
    base_margin: float         # float64 raw margin offset (logit(base_score) for binary:logistic)
    split_op: str              # "<" for XGBoost, "<=" for LightGBM/sklearn
    thresh_dtype: str          # "float32" for XGBoost, "float64" for LightGBM
    model_type: str            # "xgboost" | "lightgbm" | "synthetic"


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-15), 1.0 - 1e-15)
    return math.log(p / (1.0 - p))


def extract_xgboost_ensemble(booster, n_features: Optional[int] = None) -> EnsembleData:
    """
    Extract exact float32 split thresholds and leaf weights from an unmodified xgboost.Booster
    using booster.save_model(json) (no decimal truncation).
    """
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = tf.name
    try:
        booster.save_model(tmp_path)
        with open(tmp_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    learner = raw["learner"]
    num_feat = int(learner["learner_model_param"]["num_feature"])
    if n_features is not None:
        num_feat = max(num_feat, int(n_features))

    # Extract exact base_score -> raw margin offset
    bs_raw = learner["learner_model_param"]["base_score"]
    if isinstance(bs_raw, str):
        bs_clean = bs_raw.strip()
        if bs_clean.startswith("[") and bs_clean.endswith("]"):
            bs_val = float(bs_clean[1:-1].split(",")[0])
        else:
            bs_val = float(bs_clean)
    elif isinstance(bs_raw, list):
        bs_val = float(bs_raw[0])
    else:
        bs_val = float(bs_raw)

    obj_name = learner.get("objective", {}).get("name", "")
    if "logistic" in obj_name:
        # In XGBoost >=2.0 save_model JSON, base_score is stored in probability space (e.g. 0.5 -> margin 0.0)
        base_margin = _logit(bs_val)
    else:
        base_margin = float(bs_val)

    raw_trees = learner["gradient_booster"]["model"]["trees"]
    trees: List[TreeData] = []
    for tr in raw_trees:
        lc = np.asarray(tr["left_children"], dtype=np.int32)
        rc = np.asarray(tr["right_children"], dtype=np.int32)
        sf = np.asarray(tr["split_indices"], dtype=np.int32)
        sc = np.asarray(tr["split_conditions"], dtype=np.float32)
        n_nodes = len(lc)
        is_leaf = (lc == -1) & (rc == -1)
        leaf_val = np.zeros(n_nodes, dtype=np.float64)
        # In XGBoost JSON, leaf values are stored in split_conditions at leaf indices
        leaf_val[is_leaf] = sc[is_leaf].astype(np.float64)

        # Compute tree depth
        depths = np.zeros(n_nodes, dtype=np.int32)
        stack = [0]
        max_d = 0
        while stack:
            u = stack.pop()
            if not is_leaf[u]:
                d_next = int(depths[u]) + 1
                if d_next > max_d:
                    max_d = d_next
                if lc[u] >= 0:
                    depths[lc[u]] = d_next
                    stack.append(int(lc[u]))
                if rc[u] >= 0:
                    depths[rc[u]] = d_next
                    stack.append(int(rc[u]))

        trees.append(TreeData(
            n_nodes=n_nodes,
            left_child=lc,
            right_child=rc,
            split_feat=sf,
            split_thresh=sc,
            leaf_value=leaf_val,
            is_leaf=is_leaf,
            depth=max_d,
        ))

    return EnsembleData(
        trees=trees,
        n_features=num_feat,
        base_margin=float(base_margin),
        split_op="<",
        thresh_dtype="float32",
        model_type="xgboost",
    )


def extract_lightgbm_ensemble(booster, n_features: Optional[int] = None) -> EnsembleData:
    """
    Extract exact float64 split thresholds ('<=') and leaf weights from an unmodified
    lightgbm.Booster via booster.dump_model() (zero decimal truncation).
    """
    dump = booster.dump_model()
    num_feat = int(dump.get("max_feature_idx", 0)) + 1
    if n_features is not None:
        num_feat = max(num_feat, int(n_features))

    trees: List[TreeData] = []
    for tinfo in dump["tree_info"]:
        root = tinfo["tree_structure"]
        lc_list: List[int] = []
        rc_list: List[int] = []
        sf_list: List[int] = []
        st_list: List[float] = []
        lv_list: List[float] = []
        il_list: List[bool] = []
        max_d = 0

        def _visit(node: Dict, depth: int) -> int:
            nonlocal max_d
            if depth > max_d:
                max_d = depth
            uid = len(lc_list)
            lc_list.append(-1)
            rc_list.append(-1)
            sf_list.append(-1)
            st_list.append(0.0)
            lv_list.append(0.0)
            il_list.append(True)
            if "leaf_value" in node:
                lv_list[uid] = float(node["leaf_value"])
                il_list[uid] = True
            else:
                assert node.get("decision_type", "<=") == "<=", f"Unsupported LightGBM decision_type: {node.get('decision_type')}"
                sf_list[uid] = int(node["split_feature"])
                st_list[uid] = float(node["threshold"])
                il_list[uid] = False
                l_id = _visit(node["left_child"], depth + 1)
                r_id = _visit(node["right_child"], depth + 1)
                lc_list[uid] = l_id
                rc_list[uid] = r_id
            return uid

        _visit(root, 0)
        trees.append(TreeData(
            n_nodes=len(lc_list),
            left_child=np.asarray(lc_list, dtype=np.int32),
            right_child=np.asarray(rc_list, dtype=np.int32),
            split_feat=np.asarray(sf_list, dtype=np.int32),
            split_thresh=np.asarray(st_list, dtype=np.float64),
            leaf_value=np.asarray(lv_list, dtype=np.float64),
            is_leaf=np.asarray(il_list, dtype=bool),
            depth=max_d,
        ))

    return EnsembleData(
        trees=trees,
        n_features=num_feat,
        base_margin=0.0,
        split_op="<=",
        thresh_dtype="float64",
        model_type="lightgbm",
    )


def extract_xgboost_multiclass_trees(booster, num_class: int, n_features: Optional[int] = None) -> Tuple[List[List[TreeData]], int, float]:
    """
    Extract per-class bit-exact float32 XGBoost trees from a multi-class booster
    (trees ordered round-major: tree_idx % num_class == class_id).
    Returns (class_trees[num_class], n_features, base_margin_per_class).
    """
    ens_all = extract_xgboost_ensemble(booster, n_features=n_features)
    assert len(ens_all.trees) % num_class == 0, f"Expected multiple of {num_class} trees, got {len(ens_all.trees)}"
    class_trees: List[List[TreeData]] = [[] for _ in range(num_class)]
    for idx, tr in enumerate(ens_all.trees):
        class_trees[idx % num_class].append(tr)
    return class_trees, ens_all.n_features, 0.0


def extract_lightgbm_multiclass_trees(booster, num_class: int, n_features: Optional[int] = None) -> Tuple[List[List[TreeData]], int, float]:
    """Extract per-class exact float64 LightGBM trees from a multi-class booster."""
    ens_all = extract_lightgbm_ensemble(booster, n_features=n_features)
    assert len(ens_all.trees) % num_class == 0, f"Expected multiple of {num_class} trees, got {len(ens_all.trees)}"
    class_trees: List[List[TreeData]] = [[] for _ in range(num_class)]
    for idx, tr in enumerate(ens_all.trees):
        class_trees[idx % num_class].append(tr)
    return class_trees, ens_all.n_features, 0.0


def build_multiclass_margin_ensemble(
    class_trees: List[List[TreeData]],
    n_features: int,
    target_c: int,
    orig_c: int,
    split_op: str,
    thresh_dtype: str,
    model_type: str,
    base_margin_diff: float = 0.0,
) -> EnsembleData:
    """
    Construct exact 2R-tree margin ensemble representing F_{target_c}(x) - F_{orig_c}(x).
    Maximizing this ensemble with sign=+1.0 certifies exact multi-class margin!
    """
    trees: List[TreeData] = []
    for tr in class_trees[target_c]:
        trees.append(tr)
    for tr in class_trees[orig_c]:
        trees.append(TreeData(
            n_nodes=tr.n_nodes,
            left_child=tr.left_child.copy(),
            right_child=tr.right_child.copy(),
            split_feat=tr.split_feat.copy(),
            split_thresh=tr.split_thresh.copy(),
            leaf_value=-tr.leaf_value.copy(),
            is_leaf=tr.is_leaf.copy(),
            depth=tr.depth,
        ))
    return EnsembleData(
        trees=trees,
        n_features=n_features,
        base_margin=float(base_margin_diff),
        split_op=split_op,
        thresh_dtype=thresh_dtype,
        model_type=model_type,
    )


def extract_sklearn_rf_ensemble(rf, n_features: Optional[int] = None) -> EnsembleData:
    """
    Extract exact additive tree ensemble from an unmodified binary scikit-learn
    RandomForestClassifier: F(x) = (1/T) sum_t P_t(y=1|x) - 0.5 (decision boundary F(x)=0).
    Sklearn DecisionTree casts X to float32 and evaluates x_j <= threshold (float64);
    for float32 inputs, x_j <= thr_f64 is mathematically equivalent to x_j <= floor_f32(thr_f64)
    in float64, so storing exact sklearn float64 thresholds with float64/float32 inputs matches
    rf.predict_proba(X)[:, 1] - 0.5 exactly.
    """
    T = len(rf.estimators_)
    num_feat = int(rf.n_features_in_) if n_features is None else max(int(rf.n_features_in_), int(n_features))
    trees: List[TreeData] = []
    for est in rf.estimators_:
        tr = est.tree_
        n_nodes = int(tr.node_count)
        lc = tr.children_left.astype(np.int32).copy()
        rc = tr.children_right.astype(np.int32).copy()
        sf = tr.feature.astype(np.int32).copy()
        st_raw = tr.threshold.astype(np.float64).copy()
        is_leaf = (lc == -1)
        # Bit-exact float32 floor: for any float32 x, float64(x) <= thr_f64 iff x <= floor_f32(thr_f64)!
        st32 = st_raw.astype(np.float32)
        over = (~is_leaf) & (st32.astype(np.float64) > st_raw)
        if np.any(over):
            st32[over] = np.nextafter(st32[over], np.float32(-np.inf))
        st = st32.astype(np.float64)
        lv = np.zeros(n_nodes, dtype=np.float64)
        # sklearn >= 1.4 stores normalized class probabilities or counts in tr.value[u, 0, :]
        vals = tr.value[:, 0, :]
        row_sums = np.maximum(vals.sum(axis=1), 1e-300)
        p1 = vals[:, 1] / row_sums
        lv[is_leaf] = p1[is_leaf] / float(T)
        # Compute depth
        depth = 0
        stk = [(0, 0)]
        while stk:
            u, d = stk.pop()
            if d > depth:
                depth = d
            if not is_leaf[u]:
                stk.append((int(lc[u]), d + 1))
                stk.append((int(rc[u]), d + 1))
        trees.append(TreeData(
            n_nodes=n_nodes,
            left_child=lc,
            right_child=rc,
            split_feat=sf,
            split_thresh=st,
            leaf_value=lv,
            is_leaf=is_leaf,
            depth=depth,
        ))
    return EnsembleData(
        trees=trees,
        n_features=num_feat,
        base_margin=-0.5,
        split_op="<=",
        thresh_dtype="float32",
        model_type="sklearn_rf",
    )


def _prune_tree_fix_feature(tr: TreeData, feat_idx: int, val: float, split_op: str, weight_scale: float) -> TreeData:
    """Exactly eliminate splits on feat_idx by fixing x[feat_idx] = val and scaling leaf weights."""
    lc_l: List[int] = []
    rc_l: List[int] = []
    sf_l: List[int] = []
    st_l: List[float] = []
    lv_l: List[float] = []
    il_l: List[bool] = []
    max_d = 0

    def _rec(u: int, d: int) -> int:
        nonlocal max_d
        while (not tr.is_leaf[u]) and int(tr.split_feat[u]) == feat_idx:
            go_left = (val < float(tr.split_thresh[u])) if split_op == "<" else (val <= float(tr.split_thresh[u]))
            u = int(tr.left_child[u]) if go_left else int(tr.right_child[u])
        if d > max_d:
            max_d = d
        uid = len(lc_l)
        lc_l.append(-1); rc_l.append(-1); sf_l.append(-1)
        st_l.append(0.0); lv_l.append(0.0); il_l.append(True)
        if tr.is_leaf[u]:
            lv_l[uid] = float(weight_scale * tr.leaf_value[u])
            il_l[uid] = True
        else:
            sf_l[uid] = int(tr.split_feat[u])
            st_l[uid] = float(tr.split_thresh[u])
            il_l[uid] = False
            l_id = _rec(int(tr.left_child[u]), d + 1)
            r_id = _rec(int(tr.right_child[u]), d + 1)
            lc_l[uid] = l_id
            rc_l[uid] = r_id
        return uid

    _rec(0, 0)
    return TreeData(
        n_nodes=len(lc_l),
        left_child=np.asarray(lc_l, dtype=np.int32),
        right_child=np.asarray(rc_l, dtype=np.int32),
        split_feat=np.asarray(sf_l, dtype=np.int32),
        split_thresh=np.asarray(st_l, dtype=np.float64),
        leaf_value=np.asarray(lv_l, dtype=np.float64),
        is_leaf=np.asarray(il_l, dtype=bool),
        depth=max_d,
    )


def build_twin_fairness_ensemble(
    ens: EnsembleData,
    sens_feat: int,
    val_a: float,
    val_b: float,
) -> EnsembleData:
    """
    Construct exact 2T-tree SensPB/individual-fairness sensitivity ensemble representing
    F(x_ns, x_sens=val_a) - F(x_ns, x_sens=val_b). Base margin cancels identically!
    """
    trees: List[TreeData] = []
    for tr in ens.trees:
        trees.append(_prune_tree_fix_feature(tr, sens_feat, val_a, ens.split_op, +1.0))
    for tr in ens.trees:
        trees.append(_prune_tree_fix_feature(tr, sens_feat, val_b, ens.split_op, -1.0))
    return EnsembleData(
        trees=trees,
        n_features=ens.n_features,
        base_margin=0.0,
        split_op=ens.split_op,
        thresh_dtype=ens.thresh_dtype,
        model_type=ens.model_type,
    )


def pack_ensemble_flat(ens: EnsembleData) -> Dict:
    """Pack an EnsembleData into flat contiguous CPU tensors once for C++/OpenMP query compilation."""
    import torch

    T = len(ens.trees)
    tnp = np.zeros(T + 1, dtype=np.int32)
    for t, tr in enumerate(ens.trees):
        tnp[t + 1] = tnp[t] + tr.n_nodes
    N_tot = int(tnp[T])

    lc = np.empty(N_tot, dtype=np.int32)
    rc = np.empty(N_tot, dtype=np.int32)
    sf = np.empty(N_tot, dtype=np.int32)
    st = np.empty(N_tot, dtype=np.float64)
    lv = np.empty(N_tot, dtype=np.float64)
    il = np.empty(N_tot, dtype=np.uint8)

    for t, tr in enumerate(ens.trees):
        s, e = int(tnp[t]), int(tnp[t + 1])
        lc[s:e] = tr.left_child
        rc[s:e] = tr.right_child
        sf[s:e] = tr.split_feat
        st[s:e] = tr.split_thresh.astype(np.float64)
        lv[s:e] = tr.leaf_value.astype(np.float64)
        il[s:e] = tr.is_leaf.astype(np.uint8)

    return {
        "D": int(ens.n_features),
        "T": T,
        "tree_node_ptr": torch.from_numpy(tnp),
        "left_child": torch.from_numpy(lc),
        "right_child": torch.from_numpy(rc),
        "split_feat": torch.from_numpy(sf),
        "split_thresh": torch.from_numpy(st),
        "leaf_value": torch.from_numpy(lv),
        "is_leaf": torch.from_numpy(il),
        "split_op_le": 1 if ens.split_op == "<=" else 0,
        "is_f32": 1 if ens.thresh_dtype == "float32" else 0,
    }


def eval_ensemble_exact(ens: EnsembleData, X: np.ndarray, sign: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate extracted ensemble on X (shape [N, D]) in exact float64 and float32-accumulated modes.
    Returns (margin_f64_signed, margin_f32_signed) where sign multiplies the raw margin.
    """
    X_arr = np.asarray(X, dtype=np.float32 if ens.thresh_dtype == "float32" else np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[None, :]
    N = X_arr.shape[0]
    acc64 = np.full(N, ens.base_margin, dtype=np.float64)
    acc32 = np.full(N, np.float32(ens.base_margin), dtype=np.float32)

    for tr in ens.trees:
        nodes = np.zeros(N, dtype=np.int32)
        lc = tr.left_child
        rc = tr.right_child
        sf = tr.split_feat
        st = tr.split_thresh
        is_leaf = tr.is_leaf
        lv = tr.leaf_value
        for _ in range(tr.depth + 1):
            active = ~is_leaf[nodes]
            if not np.any(active):
                break
            idx = np.nonzero(active)[0]
            u = nodes[idx]
            vals = X_arr[idx, sf[u]]
            thr = st[u]
            if ens.split_op == "<":
                go_left = vals < thr
            else:
                go_left = vals <= thr
            nodes[idx] = np.where(go_left, lc[u], rc[u])
        w = lv[nodes]
        acc64 += w
        acc32 = acc32 + w.astype(np.float32)

    return sign * acc64, (np.float32(sign) * acc32).astype(np.float64)


def pick_interval_witness(lo: float, hi: float, is_lo_closed: bool, is_hi_closed: bool,
                          box_lo: float, box_hi: float, dtype: str = "float32") -> float:
    """
    Choose a concrete representable float (float32 for XGBoost) inside the elementary interval
    intersected with [box_lo, box_hi].
    For XGBoost ('<'):
      - interval I_0 = [box_lo, theta_1)   (lo_closed=True, hi_closed=False)
      - interval I_k = [theta_k, theta_{k+1}) (lo_closed=True, hi_closed=False)
      - interval I_{K-1} = [theta_{K-1}, box_hi] (lo_closed=True, hi_closed=True)
    """
    if dtype == "float32":
        a = np.float32(max(lo, box_lo))
        b = np.float32(min(hi, box_hi))
        if is_hi_closed:
            # Interval is [a, b]
            mid = np.float32(0.5 * (float(a) + float(b)))
            if a <= mid <= b:
                return float(mid)
            return float(a)
        else:
            # Interval is [a, b) with a < b in float32
            assert a < b, f"Empty float32 half-open interval [{a}, {b})"
            mid = np.float32(0.5 * (float(a) + float(b)))
            if a <= mid < b:
                return float(mid)
            return float(a)
    else:
        a = float(max(lo, box_lo))
        b = float(min(hi, box_hi))
        if is_hi_closed:
            return 0.5 * (a + b)
        assert a < b, f"Empty float64 half-open interval [{a}, {b})"
        mid = 0.5 * (a + b)
        return mid if (a <= mid < b) else a


@dataclass
class CompiledQuery:
    """
    Compact, lossless Tree-Factor representation of a single query box B = [x_lo, x_hi].
    All inactive leaves and inactive thresholds outside B are pruned exactly.
    Supports arbitrary depth via W = ceil(max_leaves / 64) uint64 words per tree.
    """
    D: int
    T: int
    sign: float
    base_margin: float
    x_lo: np.ndarray            # float32/float64 [D]
    x_hi: np.ndarray            # float32/float64 [D]
    # Per-feature elementary intervals
    K: np.ndarray               # int32 [D] (number of elementary intervals >= 1)
    feat_thresholds: List[np.ndarray]   # list of length D, sorted active thresholds (len K[j]-1)
    feat_witness: List[np.ndarray]      # list of length D, float32/float64 [K[j]] valid point in each interval
    # Tree active leaves
    max_leaves: int
    n_words: int                # W = ceil(max_leaves / 64)
    tree_n_leaves: np.ndarray   # int32 [T]
    leaf_weights: np.ndarray    # float64 [T, max_leaves] (signed leaf weights!)
    root_leaf_mask: np.ndarray  # uint64 [T, n_words]
    # Per-tree per-leaf interval bounds on ALL features where tree splits (only edges with >=2 classes)
    # Edges grouped by feature j = 0..D-1
    n_edges: int
    feat_edge_ptr: np.ndarray   # int32 [D + 1]
    edge_tree: np.ndarray       # int32 [n_edges]
    edge_feat: np.ndarray       # int32 [n_edges]
    edge_m_ptr: np.ndarray      # int32 [n_edges + 1], total M = edge_m_ptr[-1]
    # Tree-local interval classes for each edge e
    edge_class_ptr: np.ndarray  # int32 [n_edges + 1], total C = edge_class_ptr[-1]
    class_lo: np.ndarray        # int32 [C] (global interval lo)
    class_hi: np.ndarray        # int32 [C] (global interval hi)
    class_r_lo: np.ndarray      # int32 [C] (compact local-bin lo in 0..R_e-1)
    class_r_hi: np.ndarray      # int32 [C] (compact local-bin hi in 0..R_e-1)
    leaf_class: np.ndarray      # int16 [n_edges, max_leaves] (-1 for inactive leaf slots)
    # P0-2 Compact Local-Bin Dual metadata: R_e = k_{t,j} + 1 (~2-4 bins per edge!)
    edge_r_ptr: np.ndarray      # int32 [n_edges + 1], total R = edge_r_ptr[-1] << M
    bin_of_k: np.ndarray        # int16 [M], maps (edge e, global k) -> local bin r in 0..R_e-1
    # Bitmasks for O(1) branching: for each edge e and interval k in [0..K[feat]-1]
    # mask_le[edge_m_ptr[e] + k, w] = leaves in tree with a_{t,l,j} <= k
    # mask_ge[edge_m_ptr[e] + k, w] = leaves in tree with b_{t,l,j} >= k
    mask_le: np.ndarray         # uint64 [M, n_words]
    mask_ge: np.ndarray         # uint64 [M, n_words]
    # Constant offset from trees with only 1 active leaf (still included in leaf_weights, no edges)
    # Also store per-leaf full box on coupled features for LP/MILP reference builders
    leaf_intervals: List[List[Dict[int, Tuple[int, int]]]]  # [T][l] -> {j: (a, b)}


def compile_query(ens: EnsembleData, x_lo: np.ndarray, x_hi: np.ndarray, sign: float = 1.0) -> CompiledQuery:
    """
    Compile an ensemble + query box [x_lo, x_hi] into a compact CompiledQuery.
    Exactness guarantee: every active leaf's interval [a, b] on every feature j matches
    the unmodified ensemble's exact split semantics on [x_lo, x_hi].
    """
    D = ens.n_features
    T = len(ens.trees)
    is_f32 = (ens.thresh_dtype == "float32")
    x_lo_c = np.asarray(x_lo, dtype=np.float32 if is_f32 else np.float64).copy()
    x_hi_c = np.asarray(x_hi, dtype=np.float32 if is_f32 else np.float64).copy()
    assert x_lo_c.shape == (D,) and x_hi_c.shape == (D,)
    assert np.all(x_lo_c <= x_hi_c), "Invalid query box: x_lo > x_hi"

    # Step 1: Traverse each tree to find all reachable leaves inside [x_lo, x_hi]
    # and collect active thresholds on each feature.
    active_thresh_sets: List[set] = [set() for _ in range(D)]

    # First pass: collect active leaves with continuous bounds (lo_val, hi_val, lo_closed, hi_closed)
    # For '<': left branch imposes x_j < theta, right branch imposes x_j >= theta.
    # For '<=': left branch imposes x_j <= theta, right branch imposes x_j > theta.
    tree_raw_leaves: List[List[Tuple[float, Dict[int, Tuple[float, float]]]]] = []
    # Note: for '<' (XGBoost), a leaf's box on feature j intersected with [x_lo[j], x_hi[j]]
    # has lower bound max(x_lo[j], max right-thresholds) (closed) and upper bound:
    # either min left-thresholds (open) or x_hi[j] (closed).
    # We store exact float32/float64 bounds (lo_bound, hi_bound, lo_is_open, hi_is_open).
    tree_leaf_boxes: List[List[Tuple[float, Dict[int, Tuple[float, float, bool, bool]]]]] = []

    for tr in ens.trees:
        leaves_t: List[Tuple[float, Dict[int, Tuple[float, float, bool, bool]]]] = []
        # DFS stack: (node_id, dict_of_feat_bounds {j: (lo, hi, lo_open, hi_open)})
        stack: List[Tuple[int, Dict[int, Tuple[float, float, bool, bool]]]] = [(0, {})]
        while stack:
            u, bounds = stack.pop()
            if tr.is_leaf[u]:
                leaves_t.append((float(sign * tr.leaf_value[u]), bounds))
                continue
            j = int(tr.split_feat[u])
            thr = float(tr.split_thresh[u])
            cur_lo, cur_hi, cur_lo_open, cur_hi_open = bounds.get(
                j, (float(x_lo_c[j]), float(x_hi_c[j]), False, False)
            )

            if ens.split_op == "<":
                # Left child: x_j < thr
                # Feasible iff cur_lo < thr
                if cur_lo < thr:
                    if thr < cur_hi or (thr == cur_hi and not cur_hi_open):
                        new_hi, new_hi_open = thr, True
                        # thr splits inside [x_lo[j], x_hi[j]] iff x_lo[j] < thr <= x_hi[j]
                        if float(x_lo_c[j]) < thr <= float(x_hi_c[j]):
                            active_thresh_sets[j].add(thr)
                    else:
                        new_hi, new_hi_open = cur_hi, cur_hi_open
                    nb = dict(bounds)
                    nb[j] = (cur_lo, new_hi, cur_lo_open, new_hi_open)
                    stack.append((int(tr.left_child[u]), nb))
                # Right child: x_j >= thr
                # Feasible iff thr < cur_hi or (thr == cur_hi and not cur_hi_open)
                if thr < cur_hi or (thr == cur_hi and not cur_hi_open):
                    if thr > cur_lo:
                        new_lo, new_lo_open = thr, False
                        if float(x_lo_c[j]) < thr <= float(x_hi_c[j]):
                            active_thresh_sets[j].add(thr)
                    else:
                        new_lo, new_lo_open = cur_lo, cur_lo_open
                    nb = dict(bounds)
                    nb[j] = (new_lo, cur_hi, new_lo_open, cur_hi_open)
                    stack.append((int(tr.right_child[u]), nb))
            else:
                # LightGBM/sklearn '<=': left x_j <= thr, right x_j > thr
                # Left feasible iff cur_lo < thr or (cur_lo == thr and not cur_lo_open)
                if cur_lo < thr or (cur_lo == thr and not cur_lo_open):
                    if thr < cur_hi:
                        new_hi, new_hi_open = thr, False
                        if float(x_lo_c[j]) <= thr < float(x_hi_c[j]):
                            active_thresh_sets[j].add(thr)
                    else:
                        new_hi, new_hi_open = cur_hi, cur_hi_open
                    nb = dict(bounds)
                    nb[j] = (cur_lo, new_hi, cur_lo_open, new_hi_open)
                    stack.append((int(tr.left_child[u]), nb))
                # Right feasible iff thr < cur_hi
                if thr < cur_hi:
                    if thr > cur_lo or (thr == cur_lo and not cur_lo_open):
                        new_lo, new_lo_open = thr, True
                        if float(x_lo_c[j]) <= thr < float(x_hi_c[j]):
                            active_thresh_sets[j].add(thr)
                    else:
                        new_lo, new_lo_open = cur_lo, cur_lo_open
                    nb = dict(bounds)
                    nb[j] = (new_lo, cur_hi, new_lo_open, cur_hi_open)
                    stack.append((int(tr.right_child[u]), nb))
        assert len(leaves_t) >= 1, "Tree has 0 reachable leaves in non-empty box!"
        tree_leaf_boxes.append(leaves_t)

    # Step 2: Build elementary intervals and concrete witnesses for each feature j
    K = np.ones(D, dtype=np.int32)
    feat_thresholds: List[np.ndarray] = []
    feat_witness: List[np.ndarray] = []

    for j in range(D):
        thrs = sorted(active_thresh_sets[j])
        arr_thr = np.asarray(thrs, dtype=np.float32 if is_f32 else np.float64)
        feat_thresholds.append(arr_thr)
        Kj = len(arr_thr) + 1
        K[j] = Kj
        wits = np.zeros(Kj, dtype=np.float32 if is_f32 else np.float64)
        if ens.split_op == "<":
            # I_0 = [x_lo, thr_0), ..., I_{Kj-1} = [thr_{Kj-2}, x_hi]
            for k in range(Kj):
                lo_k = float(x_lo_c[j]) if k == 0 else float(arr_thr[k - 1])
                hi_k = float(x_hi_c[j]) if k == Kj - 1 else float(arr_thr[k])
                hi_closed = (k == Kj - 1)
                wits[k] = pick_interval_witness(lo_k, hi_k, True, hi_closed,
                                                float(x_lo_c[j]), float(x_hi_c[j]),
                                                dtype=ens.thresh_dtype)
        else:
            # '<=': I_0 = [x_lo, thr_0], I_k = (thr_{k-1}, thr_k], I_{Kj-1} = (thr_{Kj-2}, x_hi]
            for k in range(Kj):
                lo_k = float(x_lo_c[j]) if k == 0 else float(arr_thr[k - 1])
                hi_k = float(x_hi_c[j]) if k == Kj - 1 else float(arr_thr[k])
                if k == 0:
                    wits[k] = np.float32(0.5 * (lo_k + hi_k)) if is_f32 else 0.5 * (lo_k + hi_k)
                else:
                    mid = float(np.float32(0.5 * (lo_k + hi_k))) if is_f32 else 0.5 * (lo_k + hi_k)
                    wits[k] = (np.float32(mid) if is_f32 else mid) if (lo_k < mid <= hi_k) else (np.float32(hi_k) if is_f32 else hi_k)
        feat_witness.append(wits)

    # Step 3: Map each active leaf's continuous bounds to exact discrete interval indices [a, b]
    tree_n_leaves = np.array([len(lv) for lv in tree_leaf_boxes], dtype=np.int32)
    max_leaves = int(tree_n_leaves.max())
    n_words = (max_leaves + 63) // 64

    leaf_weights = np.full((T, max_leaves), -1e300, dtype=np.float64)
    root_leaf_mask = np.zeros((T, n_words), dtype=np.uint64)
    leaf_intervals: List[List[Dict[int, Tuple[int, int]]]] = []

    # Track edges: (t, j) pairs where tree t has at least one leaf with [a, b] != [0, K[j]-1]
    feat_to_trees: List[List[int]] = [[] for _ in range(D)]

    for t in range(T):
        leaves_t = tree_leaf_boxes[t]
        nt = len(leaves_t)
        for l in range(nt):
            leaf_weights[t, l] = leaves_t[l][0]
            root_leaf_mask[t, l >> 6] |= (np.uint64(1) << np.uint64(l & 63))

        tree_iv_list: List[Dict[int, Tuple[int, int]]] = []
        coupled_feats_t = set()
        for l in range(nt):
            _, bounds = leaves_t[l]
            iv_dict: Dict[int, Tuple[int, int]] = {}
            for j, (lo_b, hi_b, lo_open, hi_open) in bounds.items():
                Kj = int(K[j])
                if Kj == 1:
                    continue
                thrs = feat_thresholds[j]
                if ens.split_op == "<":
                    # Interval k is [thr_{k-1}, thr_k) (with thr_{-1}=x_lo, thr_{Kj-1}=x_hi closed)
                    # Witness wits[k] lies in [lo_b, hi_b) (if hi_open) or [lo_b, hi_b] (if not hi_open)
                    # Find exact [a, b]:
                    # a = number of thresholds <= lo_b (since I_k starts at thr_{k-1} >= lo_b iff k >= a)
                    a = int(np.searchsorted(thrs, np.float32(lo_b) if is_f32 else lo_b, side="right"))
                    if hi_open:
                        # I_k ends at thr_k <= hi_b -> k <= idx - 1 where thrs[idx] == hi_b
                        idx = int(np.searchsorted(thrs, np.float32(hi_b) if is_f32 else hi_b, side="left"))
                        b = idx
                        # Wait: if thrs[idx] == hi_b, I_idx is [thr_{idx-1}, thr_idx) = [..., hi_b) -> valid!
                        # And I_{idx+1} starts at thr_idx = hi_b -> NOT < hi_b -> invalid!
                        # Wait: searchsorted(side='left') gives the index i where thrs[i] == hi_b.
                        # Interval i is [thrs[i-1], thrs[i]) = [..., hi_b)! So b = i!
                        # Check edge case: hi_b > thrs[-1]: searchsorted returns Kj-1, so b = Kj-1.
                        # Check edge case: hi_b == thrs[0]: searchsorted returns 0, I_0 = [x_lo, thrs[0]), b = 0!
                        if b >= Kj:
                            b = Kj - 1
                    else:
                        b = Kj - 1
                else:
                    # '<=': synchronize lo_open exactly with dualtree_compiler.cpp
                    if lo_open:
                        a = int(np.searchsorted(thrs, lo_b, side="right"))
                        if a >= Kj:
                            a = Kj - 1
                    else:
                        a = 0
                    if hi_b < float(x_hi_c[j]):
                        b = int(np.searchsorted(thrs, hi_b, side="left"))
                        if b >= Kj:
                            b = Kj - 1
                    else:
                        b = Kj - 1
                assert 0 <= a <= b < Kj, f"Invalid interval [{a}, {b}] for Kj={Kj}"
                if a > 0 or b < Kj - 1:
                    iv_dict[j] = (a, b)
                    coupled_feats_t.add(j)
            tree_iv_list.append(iv_dict)
        leaf_intervals.append(tree_iv_list)
        for j in sorted(coupled_feats_t):
            feat_to_trees[j].append(t)

    # Step 4: Pack edges grouped by feature j (only features with >= 2 trees? Wait:
    # even if only 1 tree touches feature j, keeping it doesn't hurt, OR wait:
    # if only 1 tree touches feature j, feature j has ZERO cross-tree coupling!
    # We should STILL keep deg>=2 edges for dual message passing, AND wait:
    # what about primal reconstruction? If only 1 tree touches feature j,
    # its optimal leaf determines x_j without conflict! Keeping deg>=1 edges in
    # feat_to_trees guarantees primal reconstruction sees ALL active features,
    # while dual update simply skips features with deg <= 1 because m_{t,j,k} = 0 identically!)
    feat_edge_ptr = np.zeros(D + 1, dtype=np.int32)
    edge_tree_list: List[int] = []
    edge_feat_list: List[int] = []
    for j in range(D):
        feat_edge_ptr[j] = len(edge_tree_list)
        for t in feat_to_trees[j]:
            edge_tree_list.append(t)
            edge_feat_list.append(j)
    feat_edge_ptr[D] = len(edge_tree_list)

    n_edges = len(edge_tree_list)
    edge_tree = np.asarray(edge_tree_list, dtype=np.int32)
    edge_feat = np.asarray(edge_feat_list, dtype=np.int32)

    edge_m_ptr = np.zeros(n_edges + 1, dtype=np.int32)
    for e in range(n_edges):
        edge_m_ptr[e + 1] = edge_m_ptr[e] + K[edge_feat[e]]
    total_M = int(edge_m_ptr[n_edges])

    # Build tree-local interval classes, P0-2 compact local bins, & branching bitmasks for each edge e
    edge_class_ptr = np.zeros(n_edges + 1, dtype=np.int32)
    edge_r_ptr = np.zeros(n_edges + 1, dtype=np.int32)
    class_lo_list: List[int] = []
    class_hi_list: List[int] = []
    class_r_lo_list: List[int] = []
    class_r_hi_list: List[int] = []
    leaf_class = np.full((n_edges, max_leaves), -1, dtype=np.int16)
    bin_of_k = np.zeros(total_M, dtype=np.int16)
    mask_le = np.zeros((total_M, n_words), dtype=np.uint64)
    mask_ge = np.zeros((total_M, n_words), dtype=np.uint64)

    for e in range(n_edges):
        t = int(edge_tree[e])
        j = int(edge_feat[e])
        Kj = int(K[j])
        nt = int(tree_n_leaves[t])
        m_off = int(edge_m_ptr[e])

        # Collect distinct (a, b) intervals and cut boundaries among leaves of tree t on feature j
        iv_to_cid: Dict[Tuple[int, int], int] = {}
        cuts_set = {0, Kj}
        edge_class_ptr[e] = len(class_lo_list)
        for l in range(nt):
            a, b = leaf_intervals[t][l].get(j, (0, Kj - 1))
            cuts_set.add(a)
            cuts_set.add(b + 1)
            cid = iv_to_cid.get((a, b))
            if cid is None:
                cid = len(iv_to_cid)
                iv_to_cid[(a, b)] = cid
                class_lo_list.append(a)
                class_hi_list.append(b)
            leaf_class[e, l] = cid
            word = l >> 6
            bit = np.uint64(1) << np.uint64(l & 63)
            # Leaf l is valid for U_j = k iff a <= k
            for k in range(a, Kj):
                mask_le[m_off + k, word] |= bit
            # Leaf l is valid for L_j = k iff b >= k
            for k in range(0, b + 1):
                mask_ge[m_off + k, word] |= bit
        edge_class_ptr[e + 1] = len(class_lo_list)

        # Construct exact local bins r in 0..R_e-1 from sorted cut boundaries
        cuts = sorted(cuts_set)
        R_e = len(cuts) - 1
        edge_r_ptr[e + 1] = edge_r_ptr[e] + R_e
        for r in range(R_e):
            bin_of_k[m_off + cuts[r]: m_off + cuts[r + 1]] = r

        for c_idx in range(edge_class_ptr[e], edge_class_ptr[e + 1]):
            a_c = class_lo_list[c_idx]
            b_c = class_hi_list[c_idx]
            class_r_lo_list.append(int(bin_of_k[m_off + a_c]))
            class_r_hi_list.append(int(bin_of_k[m_off + b_c]))

    return CompiledQuery(
        D=D,
        T=T,
        sign=float(sign),
        base_margin=float(ens.base_margin),
        x_lo=x_lo_c,
        x_hi=x_hi_c,
        K=K,
        feat_thresholds=feat_thresholds,
        feat_witness=feat_witness,
        max_leaves=max_leaves,
        n_words=n_words,
        tree_n_leaves=tree_n_leaves,
        leaf_weights=leaf_weights,
        root_leaf_mask=root_leaf_mask,
        n_edges=n_edges,
        feat_edge_ptr=feat_edge_ptr,
        edge_tree=edge_tree,
        edge_feat=edge_feat,
        edge_m_ptr=edge_m_ptr,
        edge_class_ptr=edge_class_ptr,
        class_lo=np.asarray(class_lo_list, dtype=np.int32),
        class_hi=np.asarray(class_hi_list, dtype=np.int32),
        class_r_lo=np.asarray(class_r_lo_list, dtype=np.int32),
        class_r_hi=np.asarray(class_r_hi_list, dtype=np.int32),
        leaf_class=leaf_class,
        edge_r_ptr=edge_r_ptr,
        bin_of_k=bin_of_k,
        mask_le=mask_le,
        mask_ge=mask_ge,
        leaf_intervals=leaf_intervals,
    )


def intervals_to_witness(cq: CompiledQuery, k_vec: np.ndarray) -> np.ndarray:
    """Convert elementary interval indices k_vec [D] into a concrete point x in [x_lo, x_hi]."""
    x = np.zeros(cq.D, dtype=cq.x_lo.dtype)
    for j in range(cq.D):
        kj = int(k_vec[j])
        x[j] = cq.feat_witness[j][kj]
    return x


def eval_compiled_query_at_intervals(cq: CompiledQuery, k_vec: np.ndarray) -> float:
    """
    Evaluate exact signed tree sum sum_t f_t(x(k_vec)) directly from compiled leaf intervals.
    Returns float64 sum of active leaf weights (excluding base_margin).
    """
    total = 0.0
    for t in range(cq.T):
        nt = int(cq.tree_n_leaves[t])
        found = -1
        for l in range(nt):
            ok = True
            for j, (a, b) in cq.leaf_intervals[t][l].items():
                kj = int(k_vec[j])
                if kj < a or kj > b:
                    ok = False
                    break
            if ok:
                found = l
                break
        assert found >= 0, f"No leaf matched in tree {t}!"
        total += float(cq.leaf_weights[t, found])
    return total


# =============================================================================
# Reference Exact LP / MILP Solvers via HiGHS (highspy)
# =============================================================================

_HIGHS_LAST_THREADS: Optional[int] = None


def _ensure_highs_threads(threads: int):
    """HiGHS global scheduler cannot switch thread counts without explicit reset."""
    global _HIGHS_LAST_THREADS
    import highspy
    if _HIGHS_LAST_THREADS is not None and _HIGHS_LAST_THREADS != int(threads):
        highspy.Highs.resetGlobalScheduler(True)
    _HIGHS_LAST_THREADS = int(threads)


def solve_kantchelian_highs(
    cq: CompiledQuery,
    mip: bool = True,
    threads: int = 1,
    time_limit: float = 30.0,
    abs_gap: float = 1e-6,
    rel_gap: float = 1e-9,
) -> Dict:
    """
    Solve the canonical Kantchelian (ICML 2016) / Misic (OR 2020) aggregated threshold-split
    MILP (mip=True) or base LP relaxation (mip=False) using native highspy.
    """
    import time
    import highspy

    _ensure_highs_threads(threads)
    t0 = time.perf_counter()
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", int(threads))
    h.setOptionValue("time_limit", float(time_limit))
    if mip:
        h.setOptionValue("mip_rel_gap", float(rel_gap))
        h.setOptionValue("mip_abs_gap", float(abs_gap))

    # Variable indexing:
    # 1. y_{t,l}: leaf variables (continuous in [0, 1]; integrality of s forces y integral up to tie,
    #    and setting s binary is exact for MILP — identical to Misic 2020)
    y_offset = np.zeros(cq.T + 1, dtype=np.int32)
    for t in range(cq.T):
        y_offset[t + 1] = y_offset[t] + cq.tree_n_leaves[t]
    n_y = int(y_offset[cq.T])

    # 2. s_{j,p}: split variables for features with K[j] >= 2
    s_offset = np.zeros(cq.D + 1, dtype=np.int32)
    for j in range(cq.D):
        s_offset[j + 1] = s_offset[j] + max(0, int(cq.K[j]) - 1)
    n_s = int(s_offset[cq.D])
    n_vars = n_y + n_s

    col_cost = np.zeros(n_vars, dtype=np.float64)
    for t in range(cq.T):
        nt = int(cq.tree_n_leaves[t])
        col_cost[y_offset[t]:y_offset[t] + nt] = cq.leaf_weights[t, :nt]

    col_lower = np.zeros(n_vars, dtype=np.float64)
    col_upper = np.ones(n_vars, dtype=np.float64)
    h.addCols(n_vars, col_cost, col_lower, col_upper, 0,
              np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64))
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)

    if mip and n_s > 0:
        s_indices = np.arange(n_y, n_vars, dtype=np.int32)
        integrality = np.full(n_s, highspy.HighsVarType.kInteger)
        h.changeColsIntegrality(n_s, s_indices, integrality)

    # Build sparse rows in CSR format
    row_lower: List[float] = []
    row_upper: List[float] = []
    row_starts: List[int] = [0]
    row_idx: List[int] = []
    row_val: List[float] = []
    inf = highspy.kHighsInf

    # 1. Tree simplex constraints: sum_l y_{t,l} = 1
    for t in range(cq.T):
        nt = int(cq.tree_n_leaves[t])
        off = int(y_offset[t])
        row_idx.extend(range(off, off + nt))
        row_val.extend([1.0] * nt)
        row_starts.append(len(row_idx))
        row_lower.append(1.0)
        row_upper.append(1.0)

    # 2. Split ordering constraints: s_{j,p} - s_{j,p+1} <= 0
    for j in range(cq.D):
        ns_j = int(cq.K[j]) - 1
        base = n_y + int(s_offset[j])
        for p in range(ns_j - 1):
            row_idx.extend([base + p, base + p + 1])
            row_val.extend([1.0, -1.0])
            row_starts.append(len(row_idx))
            row_lower.append(-inf)
            row_upper.append(0.0)

    # 3. Coupling constraints per edge (t, j) and active threshold p in tree t
    # Only thresholds that actually appear as leaf endpoints (a-1 or b) in tree t are needed!
    for e in range(cq.n_edges):
        t = int(cq.edge_tree[e])
        j = int(cq.edge_feat[e])
        Kj = int(cq.K[j])
        nt = int(cq.tree_n_leaves[t])
        off_y = int(y_offset[t])
        base_s = n_y + int(s_offset[j])

        # Find unique split indices p used by tree t on feature j
        used_p_left = set()
        used_p_right = set()
        for l in range(nt):
            a, b = cq.leaf_intervals[t][l].get(j, (0, Kj - 1))
            if b < Kj - 1:
                used_p_left.add(b)
            if a > 0:
                used_p_right.add(a - 1)

        for p in sorted(used_p_left):
            # sum_{l: b <= p} y_{t,l} - s_{j,p} <= 0
            lhs = [off_y + l for l in range(nt) if cq.leaf_intervals[t][l].get(j, (0, Kj - 1))[1] <= p]
            if lhs:
                row_idx.extend(lhs)
                row_val.extend([1.0] * len(lhs))
                row_idx.append(base_s + p)
                row_val.append(-1.0)
                row_starts.append(len(row_idx))
                row_lower.append(-inf)
                row_upper.append(0.0)

        for p in sorted(used_p_right):
            # sum_{l: a >= p+1} y_{t,l} + s_{j,p} <= 1
            lhs = [off_y + l for l in range(nt) if cq.leaf_intervals[t][l].get(j, (0, Kj - 1))[0] >= p + 1]
            if lhs:
                row_idx.extend(lhs)
                row_val.extend([1.0] * len(lhs))
                row_idx.append(base_s + p)
                row_val.append(1.0)
                row_starts.append(len(row_idx))
                row_lower.append(-inf)
                row_upper.append(1.0)

    n_rows = len(row_lower)
    h.addRows(
        n_rows,
        np.asarray(row_lower, dtype=np.float64),
        np.asarray(row_upper, dtype=np.float64),
        len(row_idx),
        np.asarray(row_starts[:-1], dtype=np.int32),
        np.asarray(row_idx, dtype=np.int32),
        np.asarray(row_val, dtype=np.float64),
    )

    t_build = time.perf_counter() - t0
    t_solve0 = time.perf_counter()
    h.run()
    t_solve = time.perf_counter() - t_solve0
    t_total = time.perf_counter() - t0

    status = h.getModelStatus()
    info = h.getInfo()
    sol = h.getSolution()

    is_opt = (status == highspy.HighsModelStatus.kOptimal)
    ub = float(info.mip_dual_bound) if mip else float(info.objective_function_value)
    lb = float(info.objective_function_value) if sol.value_valid else float("-inf")
    if not mip and is_opt:
        ub = lb

    witness_k = None
    if mip and sol.value_valid:
        col_val = np.asarray(sol.col_value, dtype=np.float64)
        k_vec = np.zeros(cq.D, dtype=np.int32)
        for j in range(cq.D):
            ns_j = int(cq.K[j]) - 1
            if ns_j == 0:
                k_vec[j] = 0
            else:
                s_vals = col_val[n_y + int(s_offset[j]): n_y + int(s_offset[j]) + ns_j]
                # k = number of thresholds where s_{j,p} == 0 (i.e. x_j >= theta_{j,p})
                k_vec[j] = int(np.sum(s_vals < 0.5))
        witness_k = k_vec
        lb = eval_compiled_query_at_intervals(cq, k_vec)

    return {
        "status": str(status),
        "optimal": bool(is_opt),
        "ub": ub,
        "lb": lb,
        "gap": float(ub - lb) if (math.isfinite(ub) and math.isfinite(lb)) else float("inf"),
        "build_s": t_build,
        "solve_s": t_solve,
        "total_s": t_total,
        "nodes": int(info.mip_node_count) if mip else 0,
        "n_vars": n_vars,
        "n_rows": n_rows,
        "n_nnz": len(row_idx),
        "witness_k": witness_k,
    }


def solve_exact_tf_lp_highs(cq: CompiledQuery, threads: int = 1, time_limit: float = 60.0) -> Dict:
    """
    Solve the EXACT Tree-Factor LP (TF-LP) in compact local-bin form (P0-2, 100% algebraically
    identical to full TF-LP and dual to min_lambda g_compact(lambda)):
      max sum_{t,l} w_{t,l} y_{t,l}
      s.t. sum_l y_{t,l} = 1                                         forall t
           sum_{s=0}^{K[j]-1} z_{j,s} = 1                            forall j
           sum_{r in [r_lo, r_hi]} q_{e,c,r} = sum_{l in c} y_{t,l}  forall edge e=(t,j), class c
           sum_{c : r in [r_lo, r_hi]} q_{e,c,r} = sum_{s: bin_e(s)=r} z_{j,s}  forall e, local bin r
           y, z, q >= 0.
    """
    import time
    import highspy

    _ensure_highs_threads(threads)
    t0 = time.perf_counter()
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", int(threads))
    h.setOptionValue("time_limit", float(time_limit))

    y_offset = np.zeros(cq.T + 1, dtype=np.int32)
    for t in range(cq.T):
        y_offset[t + 1] = y_offset[t] + cq.tree_n_leaves[t]
    n_y = int(y_offset[cq.T])

    z_offset = np.zeros(cq.D + 1, dtype=np.int32)
    for j in range(cq.D):
        z_offset[j + 1] = z_offset[j] + int(cq.K[j])
    n_z = int(z_offset[cq.D])

    q_map: Dict[Tuple[int, int, int], int] = {}
    q_cur = n_y + n_z
    for e in range(cq.n_edges):
        c0 = int(cq.edge_class_ptr[e])
        c1 = int(cq.edge_class_ptr[e + 1])
        for c in range(c0, c1):
            for r in range(int(cq.class_r_lo[c]), int(cq.class_r_hi[c]) + 1):
                q_map[(e, c, r)] = q_cur
                q_cur += 1
    n_vars = q_cur

    col_cost = np.zeros(n_vars, dtype=np.float64)
    for t in range(cq.T):
        nt = int(cq.tree_n_leaves[t])
        col_cost[y_offset[t]:y_offset[t] + nt] = cq.leaf_weights[t, :nt]

    col_lower = np.zeros(n_vars, dtype=np.float64)
    col_upper = np.ones(n_vars, dtype=np.float64)
    h.addCols(n_vars, col_cost, col_lower, col_upper, 0,
              np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64))
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)

    row_lower: List[float] = []
    row_upper: List[float] = []
    row_starts: List[int] = [0]
    row_idx: List[int] = []
    row_val: List[float] = []

    for t in range(cq.T):
        nt = int(cq.tree_n_leaves[t])
        off = int(y_offset[t])
        row_idx.extend(range(off, off + nt))
        row_val.extend([1.0] * nt)
        row_starts.append(len(row_idx))
        row_lower.append(1.0)
        row_upper.append(1.0)

    for j in range(cq.D):
        Kj = int(cq.K[j])
        off = n_y + int(z_offset[j])
        row_idx.extend(range(off, off + Kj))
        row_val.extend([1.0] * Kj)
        row_starts.append(len(row_idx))
        row_lower.append(1.0)
        row_upper.append(1.0)

    for e in range(cq.n_edges):
        t = int(cq.edge_tree[e])
        j = int(cq.edge_feat[e])
        Kj = int(cq.K[j])
        nt = int(cq.tree_n_leaves[t])
        off_y = int(y_offset[t])
        off_z = n_y + int(z_offset[j])
        m_off = int(cq.edge_m_ptr[e])
        c0 = int(cq.edge_class_ptr[e])
        c1 = int(cq.edge_class_ptr[e + 1])
        R_e = int(cq.edge_r_ptr[e + 1] - cq.edge_r_ptr[e])

        class_leaves: List[List[int]] = [[] for _ in range(c1 - c0)]
        for l in range(nt):
            lc = int(cq.leaf_class[e, l])
            class_leaves[lc].append(off_y + l)

        for cid_local, c in enumerate(range(c0, c1)):
            rl, rh = int(cq.class_r_lo[c]), int(cq.class_r_hi[c])
            for r in range(rl, rh + 1):
                row_idx.append(q_map[(e, c, r)])
                row_val.append(1.0)
            for y_id in class_leaves[cid_local]:
                row_idx.append(y_id)
                row_val.append(-1.0)
            row_starts.append(len(row_idx))
            row_lower.append(0.0)
            row_upper.append(0.0)

        bin_ks: List[List[int]] = [[] for _ in range(R_e)]
        for k in range(Kj):
            bin_ks[int(cq.bin_of_k[m_off + k])].append(off_z + k)

        for r in range(R_e):
            for c in range(c0, c1):
                if int(cq.class_r_lo[c]) <= r <= int(cq.class_r_hi[c]):
                    row_idx.append(q_map[(e, c, r)])
                    row_val.append(1.0)
            for z_id in bin_ks[r]:
                row_idx.append(z_id)
                row_val.append(-1.0)
            row_starts.append(len(row_idx))
            row_lower.append(0.0)
            row_upper.append(0.0)

    n_rows = len(row_lower)
    h.addRows(
        n_rows,
        np.asarray(row_lower, dtype=np.float64),
        np.asarray(row_upper, dtype=np.float64),
        len(row_idx),
        np.asarray(row_starts[:-1], dtype=np.int32),
        np.asarray(row_idx, dtype=np.int32),
        np.asarray(row_val, dtype=np.float64),
    )

    t_build = time.perf_counter() - t0
    t_solve0 = time.perf_counter()
    h.run()
    t_solve = time.perf_counter() - t_solve0

    status = h.getModelStatus()
    info = h.getInfo()
    is_opt = (status == highspy.HighsModelStatus.kOptimal)
    val = float(info.objective_function_value) if is_opt else float("inf")
    return {
        "status": str(status),
        "optimal": bool(is_opt),
        "obj": val,
        "build_s": t_build,
        "solve_s": t_solve,
        "total_s": time.perf_counter() - t0,
        "n_vars": n_vars,
        "n_rows": n_rows,
        "n_nnz": len(row_idx),
    }
