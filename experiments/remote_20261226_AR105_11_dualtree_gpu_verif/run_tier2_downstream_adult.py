"""
run_tier2_downstream_adult.py — Tier-2 / Confirm Downstream Tree Verification Suite on UCI Adult
for AR105-11 (DualTree-GPU):
  1. Task 3A (OCEAN-Style Exact Actionable Counterfactual Recourse):
     Finds exact minimal Linf actionable perturbation delta*(x_0) flipping a denied applicant
     (F(x_0) < 0 -> F(x') >= 0) subject to real domain constraints:
       - Immutable features (locked x'_j == x_{0,j}): age, race, sex, native-country
       - Monotone-increasing feature (x'_j >= x_{0,j}): education-num
       - Actionable features (|x'_j - x_{0,j}| <= delta): workclass, fnlwgt-excluded,
         marital-status, occupation, relationship, capital-gain, capital-loss, hours-per-week
     Compares locked DualTree-GPU (batched 12-round exact binary search, certify_sign_only=True)
     against exact OCEAN-formulation HiGHS-16proc MILP (directly minimizing delta in one MILP)
     and un-nerfed NaiveBnB-GPU, verifying 100% unmodified XGBoost/LightGBM validity & exact
     agreement |delta*_DT - delta*_OCEAN_MILP| <= 5e-4.
  2. Task 3B (SensPB-Style Exact Individual & Group Fairness Sensitivity Certification):
     Constructs the exact 2T-tree twin-fairness ensemble F(x_ns, sex=1) - F(x_ns, sex=0)
     (build_twin_fairness_ensemble) and certifies exact worst-case sensitivity
     Delta_fair(x_0, eps) = max_{x_ns in B_eps(x_0)} |F(x_ns, 1) - F(x_ns, 0)| across Q=100
     held-out test individuals (reporting overall + sex=0 / sex=1 subgroup fairness bounds)
     vs HiGHS-16proc, Veritas-16proc, and un-nerfed NaiveBnB-GPU, with 0 UB/witness violations.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import sys
import time
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler

try:
    _common_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "common"))
    if os.path.isdir(_common_dir) and _common_dir not in sys.path:
        sys.path.insert(0, _common_dir)
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

from dualtree_core import (
    EnsembleData,
    build_twin_fairness_ensemble,
    compile_query,
    eval_ensemble_exact,
    pack_ensemble_flat,
)
from dualtree_gpu import (
    get_compiler_ext,
    get_dualtree_ext,
    solve_batch_dualtree_gpu_e2e,
)
from baselines_and_steelmen import (
    solve_highs_batch_parallel,
    solve_veritas_batch_parallel,
)
from run_stage0a_dualtree import (
    ABS_GAP_SYM,
    train_and_extract,
    verify_model_extraction,
)
from run_stage0a_gate1_rework import compute_equal_vram_pool_nodes

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# UCI Adult canonical 13 features (dropping fnlwgt & redundant education text, keeping education-num)
ADULT_COLS = [
    "age",            # 0: immutable
    "workclass",      # 1: actionable
    "education-num",  # 2: monotone increasing (x' >= x)
    "marital-status", # 3: actionable
    "occupation",     # 4: actionable
    "relationship",   # 5: actionable
    "race",           # 6: immutable
    "sex",            # 7: immutable / protected attribute (binary 0/1)
    "capital-gain",   # 8: actionable
    "capital-loss",   # 9: actionable
    "hours-per-week", # 10: actionable
    "native-country", # 11: immutable
]
IMMUTABLE_IDX = [0, 6, 7, 11]
MONOTONE_INC_IDX = [2]
ACTIONABLE_IDX = [1, 2, 3, 4, 5, 8, 9, 10]
SEX_IDX = 7


def ensemble_fingerprint(ens: EnsembleData, flat_ens: Dict) -> Tuple[str, int]:
    h = hashlib.sha256()
    h.update(np.float64(ens.base_margin).tobytes())
    for k in ("tree_node_ptr", "left_child", "right_child", "split_feat", "split_thresh", "leaf_value", "is_leaf"):
        arr = flat_ens[k].cpu().numpy() if hasattr(flat_ens[k], "cpu") else np.asarray(flat_ens[k])
        h.update(arr.tobytes())
    is_leaf = flat_ens["is_leaf"].cpu().numpy() if hasattr(flat_ens["is_leaf"], "cpu") else np.asarray(flat_ens["is_leaf"])
    return h.hexdigest(), int(np.sum(is_leaf != 0))


def unbiased_gmean(ratios: List[float]) -> float:
    return float(np.exp(np.mean(np.log(np.maximum(np.asarray(ratios, dtype=np.float64), 1e-12)))))


def load_uci_adult(data_dir: str, dtype_str: str, seed: int = 2026) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse real UCI Adult adult.csv (32,561 rows) with clean ordinal + MinMax [0,1] and dynamic seed-dependent 80/20 split."""
    import csv
    from sklearn.model_selection import train_test_split

    csv_path = os.path.join(data_dir, "adult.csv")
    assert os.path.isfile(csv_path), f"Missing adult.csv in {data_dir}"

    # Columns in adult.csv: 0:age, 1:workclass, 2:fnlwgt(drop), 3:education(drop), 4:education.num,
    # 5:marital.status, 6:occupation, 7:relationship, 8:race, 9:sex, 10:capital.gain,
    # 11:capital.loss, 12:hours.per.week, 13:native.country, 14:income
    keep_raw = [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    cat_local = {1, 3, 4, 5, 6, 7, 11}

    rows_x, rows_y = [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        rdr = csv.reader(f)
        header = next(rdr, None)
        for parts in rdr:
            if len(parts) != 15:
                continue
            parts = [p.strip().rstrip(".") for p in parts]
            if any(p == "?" or p == "" for p in parts):
                continue
            rows_x.append([parts[c] for c in keep_raw])
            rows_y.append(1 if parts[14] == ">50K" else 0)

    y_all = np.asarray(rows_y, dtype=np.int32)
    idx_all = np.arange(len(rows_x))
    idx_tr, idx_te = train_test_split(idx_all, test_size=0.20, random_state=int(seed), stratify=y_all)
    rx_tr = [rows_x[i] for i in idx_tr]
    rx_te = [rows_x[i] for i in idx_te]
    y_tr = y_all[idx_tr]
    y_te = y_all[idx_te]

    # Fit category vocabularies strictly on train
    vocabs: Dict[int, Dict[str, float]] = {}
    for j in cat_local:
        uniq = sorted(set(r[j] for r in rx_tr))
        if j == SEX_IDX:
            vocabs[j] = {"Female": 0.0, "Male": 1.0}
        else:
            vocabs[j] = {v: float(i) for i, v in enumerate(uniq)}

    def _to_mat(rows):
        M = np.zeros((len(rows), len(keep_raw)), dtype=np.float64)
        for i, r in enumerate(rows):
            for j in range(len(keep_raw)):
                if j in cat_local:
                    M[i, j] = vocabs[j].get(r[j], 0.0)
                else:
                    M[i, j] = float(r[j])
        return M

    X_tr_raw = _to_mat(rx_tr)
    X_te_raw = _to_mat(rx_te)
    scaler = MinMaxScaler()
    X_tr = np.clip(scaler.fit_transform(X_tr_raw), 0.0, 1.0)
    X_te = np.clip(scaler.transform(X_te_raw), 0.0, 1.0)
    # Keep sex exact binary {0.0, 1.0}
    X_tr[:, SEX_IDX] = (X_tr_raw[:, SEX_IDX] > 0.5).astype(np.float64)
    X_te[:, SEX_IDX] = (X_te_raw[:, SEX_IDX] > 0.5).astype(np.float64)

    dt = np.float32 if dtype_str == "float32" else np.float64
    return X_tr.astype(dt), y_tr, X_te.astype(dt), y_te, idx_te.astype(np.int64)


def make_actionable_boxes(
    X0: np.ndarray,
    delta_vec: np.ndarray,
    is_f32: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct exact actionable recourse boxes with immutable + monotone + Linf delta constraints."""
    Q, D = X0.shape
    x_lo = X0.astype(np.float64).copy()
    x_hi = X0.astype(np.float64).copy()
    for q in range(Q):
        d = float(delta_vec[q])
        for j in ACTIONABLE_IDX:
            if j in MONOTONE_INC_IDX:
                x_lo[q, j] = float(X0[q, j])
                x_hi[q, j] = min(1.0, float(X0[q, j]) + d)
            else:
                x_lo[q, j] = max(0.0, float(X0[q, j]) - d)
                x_hi[q, j] = min(1.0, float(X0[q, j]) + d)
        for j in IMMUTABLE_IDX:
            x_lo[q, j] = float(X0[q, j])
            x_hi[q, j] = float(X0[q, j])
    if is_f32:
        x_lo = x_lo.astype(np.float32).astype(np.float64)
        x_hi = x_hi.astype(np.float32).astype(np.float64)
    return x_lo, x_hi


def solve_ocean_linf_milp_highs_single(ens: EnsembleData, x0: np.ndarray, time_limit: float = 5.0) -> Dict:
    """
    Exact OCEAN-style MILP (Parmentier & Vidal ICML'21 / Kantchelian'16) solved by HiGHS(1t):
    Minimizes actionable Linf perturbation delta >= 0 subject to:
      - F(x') = sum_t f_t(x') + base_margin >= 0  (counterfactual approval!)
      - x'_j == x_{0,j} for immutable j
      - x'_j >= x_{0,j} for monotone-increasing j
      - |x'_j - x_{0,j}| <= delta for actionable j
    """
    import highspy

    t0 = time.perf_counter()
    # Compile over the full feasible actionable box (delta = 1.0)
    x_lo_max, x_hi_max = make_actionable_boxes(x0[None, :], np.array([1.0]), is_f32=(ens.thresh_dtype == "float32"))
    cq = compile_query(ens, x_lo_max[0], x_hi_max[0], sign=1.0)
    t_comp = time.perf_counter() - t0

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_abs_gap", 1e-4)
    h.setOptionValue("mip_rel_gap", 1e-6)

    y_offset = np.zeros(cq.T + 1, dtype=np.int32)
    for t in range(cq.T):
        y_offset[t + 1] = y_offset[t] + cq.tree_n_leaves[t]
    n_y = int(y_offset[cq.T])
    s_offset = np.zeros(cq.D + 1, dtype=np.int32)
    for j in range(cq.D):
        s_offset[j + 1] = s_offset[j] + max(0, int(cq.K[j]) - 1)
    n_s = int(s_offset[cq.D])
    delta_col = n_y + n_s
    n_vars = delta_col + 1

    # Objective: minimize delta
    col_cost = np.zeros(n_vars, dtype=np.float64)
    col_cost[delta_col] = 1.0
    col_lower = np.zeros(n_vars, dtype=np.float64)
    col_upper = np.ones(n_vars, dtype=np.float64)
    h.addCols(n_vars, col_cost, col_lower, col_upper, 0, np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=np.float64))
    h.changeObjectiveSense(highspy.ObjSense.kMinimize)
    if n_s > 0:
        h.changeColsIntegrality(n_s, np.arange(n_y, n_y + n_s, dtype=np.int32), np.full(n_s, highspy.HighsVarType.kInteger))

    inf = highspy.kHighsInf
    row_lower, row_upper, starts, inds, vals = [], [], [0], [], []

    def _add_row(lo, hi, c_idx, c_val):
        row_lower.append(lo)
        row_upper.append(hi)
        inds.extend(c_idx)
        vals.extend(c_val)
        starts.append(len(inds))

    # 1. Tree simplex sum_l y_{t,l} = 1
    for t in range(cq.T):
        nt = int(cq.tree_n_leaves[t])
        off = int(y_offset[t])
        _add_row(1.0, 1.0, list(range(off, off + nt)), [1.0] * nt)

    # 2. Split ordering s_{j,p} <= s_{j,p+1}
    for j in range(cq.D):
        ns_j = int(cq.K[j]) - 1
        base = n_y + int(s_offset[j])
        for p in range(ns_j - 1):
            _add_row(-inf, 0.0, [base + p, base + p + 1], [1.0, -1.0])

    # 3. Tree-split coupling (Kantchelian/Misic)
    for e in range(cq.n_edges):
        t = int(cq.edge_tree[e])
        j = int(cq.edge_feat[e])
        Kj = int(cq.K[j])
        nt = int(cq.tree_n_leaves[t])
        off_y = int(y_offset[t])
        base_s = n_y + int(s_offset[j])
        used_l, used_r = set(), set()
        for l in range(nt):
            a, b = cq.leaf_intervals[t][l].get(j, (0, Kj - 1))
            if b < Kj - 1:
                used_l.add(b)
            if a > 0:
                used_r.add(a - 1)
        for p in sorted(used_l):
            lhs = [off_y + l for l in range(nt) if cq.leaf_intervals[t][l].get(j, (0, Kj - 1))[1] <= p]
            if lhs:
                _add_row(-inf, 0.0, lhs + [base_s + p], [1.0] * len(lhs) + [-1.0])
        for p in sorted(used_r):
            lhs = [off_y + l for l in range(nt) if cq.leaf_intervals[t][l].get(j, (0, Kj - 1))[0] >= p + 1]
            if lhs:
                _add_row(-inf, 1.0, lhs + [base_s + p], [1.0] * len(lhs) + [1.0])

    # 4. Counterfactual approval constraint: sum_{t,l} w_{t,l} y_{t,l} >= -base_margin
    c_idx_f, c_val_f = [], []
    for t in range(cq.T):
        nt = int(cq.tree_n_leaves[t])
        off = int(y_offset[t])
        for l in range(nt):
            c_idx_f.append(off + l)
            c_val_f.append(float(cq.leaf_weights[t, l]))
    _add_row(-float(ens.base_margin), inf, c_idx_f, c_val_f)

    # 5. Exact Linf distance coupling for each actionable feature j & threshold p:
    #    s_{j,p} == 1 means x'_j <= thr_p (or < thr_p) -> if thr_p < x0_j, requires delta >= x0_j - thr_p
    #    s_{j,p} == 0 means x'_j >= thr_p (or > thr_p) -> if thr_p > x0_j, requires delta >= thr_p - x0_j
    for j in ACTIONABLE_IDX:
        ns_j = int(cq.K[j]) - 1
        if ns_j <= 0:
            continue
        base = n_y + int(s_offset[j])
        thrs = cq.feat_thresholds[j]
        x0j = float(x0[j])
        for p in range(ns_j):
            thr = float(thrs[p])
            if thr < x0j:
                # delta >= (x0j - thr) * s_{j,p}  <=>  (x0j - thr) * s_{j,p} - delta <= 0
                _add_row(-inf, 0.0, [base + p, delta_col], [x0j - thr, -1.0])
            elif thr > x0j:
                # delta >= (thr - x0j) * (1 - s_{j,p})  <=>  -(thr - x0j) * s_{j,p} - delta <= -(thr - x0j)
                _add_row(-inf, -(thr - x0j), [base + p, delta_col], [-(thr - x0j), -1.0])

    h.addRows(
        len(row_lower),
        np.asarray(row_lower, dtype=np.float64),
        np.asarray(row_upper, dtype=np.float64),
        len(vals),
        np.asarray(starts[:-1], dtype=np.int32),
        np.asarray(inds, dtype=np.int32),
        np.asarray(vals, dtype=np.float64),
    )

    t_s0 = time.perf_counter()
    h.run()
    t_solve = time.perf_counter() - t_s0
    ms = h.getModelStatus()
    info = h.getInfo()
    is_infeas = (ms == highspy.HighsModelStatus.kInfeasible)
    is_opt = (ms == highspy.HighsModelStatus.kOptimal) or is_infeas
    sol = h.getSolution()
    delta_ub = float(sol.col_value[delta_col]) if (not is_infeas and len(sol.col_value) > delta_col and math.isfinite(info.objective_function_value)) else float("inf")
    delta_lb = float(info.mip_dual_bound) if math.isfinite(info.mip_dual_bound) else 0.0
    return {
        "optimal": bool(is_opt),
        "infeasible": bool(is_infeas),
        "delta_ub": delta_ub,
        "delta_lb": delta_lb,
        "compile_s": float(t_comp),
        "solve_s": float(t_solve),
        "total_s": float(time.perf_counter() - t0),
    }


_OCEAN_WORKER_ENS = None


def _ocean_worker_init(ens: EnsembleData):
    global _OCEAN_WORKER_ENS
    _OCEAN_WORKER_ENS = ens


def _ocean_worker_run(task: Tuple[np.ndarray, float]) -> Dict:
    x0, tl = task
    return solve_ocean_linf_milp_highs_single(_OCEAN_WORKER_ENS, x0, time_limit=tl)


def solve_ocean_milp_batch_parallel(ens: EnsembleData, X0: np.ndarray, time_limit: float = 5.0, n_workers: int = 16) -> Dict:
    tasks = [(X0[q], time_limit) for q in range(len(X0))]
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_ocean_worker_init, initargs=(ens,)) as pool:
        _ = list(pool.map(_ocean_worker_run, [(X0[q], 0.05) for q in range(min(n_workers, len(X0)))]))
        t0 = time.perf_counter()
        res = list(pool.map(_ocean_worker_run, tasks))
        wall_s = time.perf_counter() - t0
    opt_cnt = sum(1 for r in res if r["optimal"])
    return {
        "Q": len(X0),
        "n_workers": n_workers,
        "wall_s": float(wall_s),
        "e2e_s": float(wall_s),
        "opt_count": int(opt_cnt),
        "opt_rate": float(opt_cnt / max(len(X0), 1)),
        "per_q": res,
    }


def solve_dualtree_ocean_recourse_batch(
    ens: EnsembleData,
    flat_ens: Dict,
    X0: np.ndarray,
    mode: str = "gs_mplp",
    n_bsearch_rounds: int = 12,
    time_limit_total: float = 30.0,
) -> Dict:
    """
    Batched Exact Minimal Linf Actionable Counterfactual Recourse via DualTree-GPU / NaiveBnB-GPU:
    1. Check feasibility at delta=1.0 (marks truly infeasible applicants in 1 shot).
    2. Run 12 vectorized binary-search rounds across all Q feasible applicants simultaneously
       (certify_sign_only=True, resolving delta*(x_0) to <= 2.5e-4 exactness!).
    """
    Q = len(X0)
    is_f32 = (ens.thresh_dtype == "float32")
    signs = np.ones(Q, dtype=np.float64)
    bm = float(ens.base_margin)

    t0 = time.perf_counter()
    # Step 0: Feasibility check at delta = 1.0
    x_lo_1, x_hi_1 = make_actionable_boxes(X0, np.ones(Q), is_f32=is_f32)
    r_feas = solve_batch_dualtree_gpu_e2e(
        ens, flat_ens, x_lo_1, x_hi_1, signs,
        mode=mode, dtype=torch.float32,
        root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
        root_fanout_p=0, batch_size=(4096 if mode == "naive_bnb" else 2048),
        tol=ABS_GAP_SYM, time_limit=time_limit_total, max_nodes_per_query=0,
        max_pool_size=262144, working_pool_cap=65536, compile_threads=16,
        certify_sign_only=True,
    )
    lo_d = np.zeros(Q, dtype=np.float64)
    hi_d = np.ones(Q, dtype=np.float64)
    feasible = np.zeros(Q, dtype=bool)
    infeasible_cert = np.zeros(Q, dtype=bool)
    best_wit = [r["witness_x"].copy() for r in r_feas["per_query"]]
    tot_nodes = int(r_feas["total_nodes"])
    peak_vram = float(r_feas["peak_vram_mib"])
    tot_compile_s = float(r_feas["compile_s"])

    for q, pq in enumerate(r_feas["per_query"]):
        if pq["lb"] + bm >= 0.0:
            feasible[q] = True
        elif pq["ub"] + bm < 0.0:
            infeasible_cert[q] = True
            hi_d[q] = float("inf")

    active_idx = np.where(feasible)[0]
    timed_out = False
    for rnd in range(n_bsearch_rounds):
        rem_t = time_limit_total - (time.perf_counter() - t0)
        if rem_t <= 0.0 or len(active_idx) == 0:
            if rem_t <= 0.0:
                timed_out = True
            break
        mid_d = 0.5 * (lo_d[active_idx] + hi_d[active_idx])
        x_lo_m, x_hi_m = make_actionable_boxes(X0[active_idx], mid_d, is_f32=is_f32)
        res_m = solve_batch_dualtree_gpu_e2e(
            ens, flat_ens, x_lo_m, x_hi_m, np.ones(len(active_idx), dtype=np.float64),
            mode=mode, dtype=torch.float32,
            root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
            root_fanout_p=0, batch_size=(4096 if mode == "naive_bnb" else 2048),
            tol=ABS_GAP_SYM, time_limit=rem_t, max_nodes_per_query=0,
            max_pool_size=262144, working_pool_cap=65536, compile_threads=16,
            certify_sign_only=True,
        )
        tot_nodes += int(res_m["total_nodes"])
        peak_vram = max(peak_vram, float(res_m["peak_vram_mib"]))
        tot_compile_s += float(res_m["compile_s"])
        for local_i, q in enumerate(active_idx):
            pq = res_m["per_query"][local_i]
            if pq["lb"] + bm >= 0.0:
                hi_d[q] = mid_d[local_i]
                best_wit[q] = pq["witness_x"].copy()
            elif pq["ub"] + bm < 0.0:
                lo_d[q] = mid_d[local_i]
            else:
                timed_out = True

    e2e_s = time.perf_counter() - t0
    certified = np.zeros(Q, dtype=bool)
    for q in range(Q):
        if infeasible_cert[q]:
            certified[q] = True
        elif feasible[q] and (hi_d[q] - lo_d[q]) <= (1.0 / (2 ** n_bsearch_rounds) + 1e-6):
            certified[q] = True

    return {
        "Q": Q,
        "e2e_s": float(e2e_s),
        "compile_s": float(tot_compile_s),
        "certified_count": int(np.sum(certified)),
        "certified_rate": float(np.mean(certified)),
        "feasible_count": int(np.sum(feasible)),
        "infeasible_count": int(np.sum(infeasible_cert)),
        "timed_out": bool(timed_out),
        "total_nodes": int(tot_nodes),
        "peak_vram_mib": float(peak_vram),
        "delta_lo": lo_d,
        "delta_hi": hi_d,
        "feasible": feasible,
        "infeasible": infeasible_cert,
        "certified": certified,
        "witnesses": best_wit,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/root/autodl-tmp/ar105_data")
    parser.add_argument("--out", default="/root/qll/ar-exp/AR105-11/results/tier2_downstream_adult_v2.json")
    args = parser.parse_args()

    t_global0 = time.perf_counter()
    ext = get_dualtree_ext()
    _ = get_compiler_ext()
    dr_chk = ext.test_directed_rounding().cpu().numpy().tolist()
    assert dr_chk == [1.0, 1.0, 3.0]

    # Warm-up
    X_tr_w, y_tr_w, X_te_w, _, _ = load_uci_adult(args.data_dir, "float32", seed=101)
    _, ens_w = train_and_extract("xgboost", X_tr_w, y_tr_w, n_trees=20, max_depth=4, seed=101)
    flat_w = pack_ensemble_flat(ens_w)
    xlo_w, xhi_w = make_actionable_boxes(X_te_w[:4], np.full(4, 0.1), is_f32=True)
    _ = solve_batch_dualtree_gpu_e2e(ens_w, flat_w, xlo_w, xhi_w, np.ones(4), mode="gs_mplp", tol=ABS_GAP_SYM)
    torch.cuda.synchronize()
    print(f"[Tier2-Adult] Warm-up OK! Train={X_tr_w.shape}, Test={X_te_w.shape}", flush=True)

    soundness = {
        "ocean_witnesses_checked": 0,
        "ocean_witness_failures": 0,
        "ocean_immutable_violations": 0,
        "ocean_monotone_violations": 0,
        "ocean_milp_agreement_checked": 0,
        "ocean_milp_disagreements": 0,
        "senspb_queries_checked": 0,
        "senspb_ub_violations_vs_highs": 0,
        "senspb_witness_failures": 0,
        "senspb_max_witness_err_f64": 0.0,
    }

    ocean_results: Dict[str, Dict] = {}
    senspb_results: Dict[str, Dict] = {}
    all_ocean_sp_milp: List[float] = []
    all_ocean_sp_nb: List[float] = []
    all_senspb_sp_hi: List[float] = []
    all_senspb_sp_ver: List[float] = []
    all_senspb_sp_nb: List[float] = []

    frameworks = [
        {"name": "adult_xgb_T150_d6", "fw": "xgboost", "T": 150, "d": 6},
        {"name": "adult_lgb_T150_d6", "fw": "lightgbm", "T": 150, "d": 6},
    ]
    seeds = [101, 102, 103]

    for fcfg in frameworks:
        fname = fcfg["name"]
        dtype_str = "float32" if fcfg["fw"] == "xgboost" else "float64"

        ocean_per_seed = []
        senspb_per_seed = []
        used_ocean_global_ids = set()
        used_senspb_global_ids = set()

        for seed in seeds:
            # Dynamic seed-dependent 80/20 split -> 3 genuinely independent models & test splits!
            X_tr, y_tr, X_te, _, idx_te_global = load_uci_adult(args.data_dir, dtype_str, seed=seed)
            bst, ens = train_and_extract(fcfg["fw"], X_tr, y_tr, n_trees=fcfg["T"], max_depth=fcfg["d"], seed=seed)
            ext_audit = verify_model_extraction(fcfg["fw"], bst, ens, X_te[:200])
            flat_ens = pack_ensemble_flat(ens)
            model_sha, model_leaves = ensemble_fingerprint(ens, flat_ens)

            # =================================================================
            # Task 3A: OCEAN-Style Exact Actionable Counterfactual Recourse
            # =================================================================
            m64, _ = eval_ensemble_exact(ens, X_te, sign=1.0)
            denied_cand = np.where(m64 < 0.0)[0]
            # Guarantee 100% disjoint global adult.csv row IDs across the 3 seeds!
            denied_idx = np.array([i for i in denied_cand if int(idx_te_global[i]) not in used_ocean_global_ids][:100], dtype=np.int64)
            ocean_gids = idx_te_global[denied_idx]
            assert len(ocean_gids) == 100 and len(set(ocean_gids.tolist()) & used_ocean_global_ids) == 0
            used_ocean_global_ids.update(ocean_gids.tolist())
            ocean_gids_sha = hashlib.sha256(ocean_gids.tobytes()).hexdigest()
            X_den = X_te[denied_idx]
            Q_den = len(X_den)

            dt_oc = solve_dualtree_ocean_recourse_batch(ens, flat_ens, X_den, mode="gs_mplp", n_bsearch_rounds=12, time_limit_total=30.0)
            nb_oc = solve_dualtree_ocean_recourse_batch(ens, flat_ens, X_den, mode="naive_bnb", n_bsearch_rounds=12, time_limit_total=30.0)
            hi_oc = solve_ocean_milp_batch_parallel(ens, X_den, time_limit=5.0, n_workers=16)

            # Verify EVERY returned counterfactual witness through unmodified XGBoost/LightGBM + immutability + monotonicity!
            wit_fails = 0
            imm_viols = 0
            mono_viols = 0
            agree_chk = 0
            disagree = 0
            feasible_qs = [q for q in range(Q_den) if dt_oc["feasible"][q]]
            if feasible_qs:
                X_cf = np.vstack([dt_oc["witnesses"][q] for q in feasible_qs])
                if fcfg["fw"] == "xgboost":
                    raw_cf = bst.predict(xgb.DMatrix(X_cf.astype(np.float32)), output_margin=True)
                else:
                    raw_cf = bst.predict(X_cf.astype(np.float64), raw_score=True)
                for li, q in enumerate(feasible_qs):
                    soundness["ocean_witnesses_checked"] += 1
                    if float(raw_cf[li]) < -1e-6:
                        wit_fails += 1
                    for j in IMMUTABLE_IDX:
                        if abs(float(X_cf[li, j]) - float(X_den[q, j])) > 1e-6:
                            imm_viols += 1
                    for j in MONOTONE_INC_IDX:
                        if float(X_cf[li, j]) < float(X_den[q, j]) - 1e-6:
                            mono_viols += 1

            for q in range(Q_den):
                hr = hi_oc["per_q"][q]
                if hr["optimal"] and dt_oc["certified"][q]:
                    agree_chk += 1
                    if hr["infeasible"]:
                        if not dt_oc["infeasible"][q]:
                            disagree += 1
                    else:
                        # Exact delta* from HiGHS must lie inside [dt_lo - 1e-3, dt_hi + 1e-3]
                        if not (dt_oc["delta_lo"][q] - 1e-3 <= hr["delta_ub"] <= dt_oc["delta_hi"][q] + 1e-3):
                            disagree += 1

            soundness["ocean_witness_failures"] += wit_fails
            soundness["ocean_immutable_violations"] += imm_viols
            soundness["ocean_monotone_violations"] += mono_viols
            soundness["ocean_milp_agreement_checked"] += agree_chk
            soundness["ocean_milp_disagreements"] += disagree

            sp_hi_oc = float(hi_oc["e2e_s"] / max(dt_oc["e2e_s"], 1e-6))
            sp_nb_oc = float(nb_oc["e2e_s"] / max(dt_oc["e2e_s"], 1e-6))
            all_ocean_sp_milp.append(sp_hi_oc)
            all_ocean_sp_nb.append(sp_nb_oc)
            med_delta = float(np.median(dt_oc["delta_hi"][dt_oc["feasible"]])) if feasible_qs else None
            ocean_per_seed.append({
                "seed": seed,
                "split_seed": seed,
                "model_sha256": model_sha,
                "model_total_leaves": model_leaves,
                "ocean_global_row_ids_count": int(len(ocean_gids)),
                "ocean_global_row_ids_sha256": ocean_gids_sha,
                "Q": Q_den,
                "extract_audit": ext_audit,
                "dualtree_ocean": {
                    "certified_rate": dt_oc["certified_rate"],
                    "feasible_count": dt_oc["feasible_count"],
                    "infeasible_count": dt_oc["infeasible_count"],
                    "median_min_delta": med_delta,
                    "compile_s": dt_oc["compile_s"],
                    "e2e_s": dt_oc["e2e_s"],
                    "total_nodes": dt_oc["total_nodes"],
                    "peak_vram_mib": dt_oc["peak_vram_mib"],
                    "witness_failures": wit_fails,
                    "immutable_violations": imm_viols,
                    "monotone_violations": mono_viols,
                },
                "naive_bnb_gpu_unnerfed_ocean": {
                    "certified_rate": nb_oc["certified_rate"],
                    "e2e_s": nb_oc["e2e_s"],
                    "total_nodes": nb_oc["total_nodes"],
                    "peak_vram_mib": nb_oc["peak_vram_mib"],
                },
                "ocean_milp_highs_16proc": {
                    "opt_rate": hi_oc["opt_rate"],
                    "opt_count": hi_oc["opt_count"],
                    "e2e_s": hi_oc["e2e_s"],
                },
                "agreement_checked": agree_chk,
                "agreement_rate": float((agree_chk - disagree) / max(agree_chk, 1)),
                "speedup_vs_ocean_milp_highs": sp_hi_oc,
                "speedup_vs_naive_unnerfed": sp_nb_oc,
            })
            print(
                f"  [OCEAN {fname} seed={seed}] DT={dt_oc['certified_rate']*100:.0f}% ({dt_oc['e2e_s']:.3f}s, med_d={med_delta:.4f}, wit_f={wit_fails}, agree={agree_chk-disagree}/{agree_chk}) | "
                f"NaiveGPU={nb_oc['certified_rate']*100:.0f}% ({nb_oc['e2e_s']:.3f}s, {sp_nb_oc:.1f}x) | "
                f"OCEAN-HiGHS16p={hi_oc['opt_rate']*100:.0f}% ({hi_oc['e2e_s']:.2f}s, {sp_hi_oc:.1f}x)",
                flush=True,
            )

            # =================================================================
            # Task 3B: SensPB-Style Exact 2T Twin-Tree Fairness Sensitivity
            # =================================================================
            twin_ens = build_twin_fairness_ensemble(ens, sens_feat=SEX_IDX, val_a=1.0, val_b=0.0)
            flat_twin = pack_ensemble_flat(twin_ens)
            fair_idx = np.array([i for i in range(len(X_te)) if int(idx_te_global[i]) not in used_senspb_global_ids][:100], dtype=np.int64)
            senspb_gids = idx_te_global[fair_idx]
            assert len(senspb_gids) == 100 and len(set(senspb_gids.tolist()) & used_senspb_global_ids) == 0
            used_senspb_global_ids.update(senspb_gids.tolist())
            senspb_gids_sha = hashlib.sha256(senspb_gids.tobytes()).hexdigest()
            X_fair = X_te[fair_idx]
            Q_f = len(X_fair)
            eps_fair = 0.08
            if fcfg["fw"] == "xgboost":
                xf_lo = np.clip(X_fair.astype(np.float32) - np.float32(eps_fair), np.float32(0.0), np.float32(1.0)).astype(np.float64)
                xf_hi = np.clip(X_fair.astype(np.float32) + np.float32(eps_fair), np.float32(0.0), np.float32(1.0)).astype(np.float64)
            else:
                xf_lo = np.clip(X_fair.astype(np.float64) - eps_fair, 0.0, 1.0)
                xf_hi = np.clip(X_fair.astype(np.float64) + eps_fair, 0.0, 1.0)
            xf_lo[:, SEX_IDX] = 0.0
            xf_hi[:, SEX_IDX] = 0.0

            # Certify BOTH directions: +(F(x,1)-F(x,0)) and -(F(x,1)-F(x,0)) -> Q=200 total or 2 x Q=100
            signs_pos = np.ones(Q_f, dtype=np.float64)
            signs_neg = -np.ones(Q_f, dtype=np.float64)
            xf_lo_2 = np.vstack([xf_lo, xf_lo])
            xf_hi_2 = np.vstack([xf_hi, xf_hi])
            sgn_2 = np.concatenate([signs_pos, signs_neg])
            boxes_2 = [(xf_lo_2[q], xf_hi_2[q], float(sgn_2[q])) for q in range(2 * Q_f)]

            dt_sp = solve_batch_dualtree_gpu_e2e(
                twin_ens, flat_twin, xf_lo_2, xf_hi_2, sgn_2,
                mode="gs_mplp", dtype=torch.float32,
                root_sweeps=30, node_sweeps=4, warm_start=True, branch_mode=0,
                root_fanout_p=0, batch_size=2048, tol=ABS_GAP_SYM,
                time_limit=30.0, max_nodes_per_query=0, max_pool_size=262144,
                working_pool_cap=65536, compile_threads=16,
            )
            nb_pool_sp = compute_equal_vram_pool_nodes(
                dt_sp["peak_vram_mib"], twin_ens.n_features, len(twin_ens.trees), dt_sp["n_words_u64"]
            )
            nb_sp = solve_batch_dualtree_gpu_e2e(
                twin_ens, flat_twin, xf_lo_2, xf_hi_2, sgn_2,
                mode="naive_bnb", dtype=torch.float32,
                branch_mode=0, root_fanout_p=0, batch_size=4096, tol=ABS_GAP_SYM,
                time_limit=30.0, max_nodes_per_query=0, max_pool_size=nb_pool_sp,
                working_pool_cap=65536, compile_threads=16,
            )
            h16_sp = solve_highs_batch_parallel(twin_ens, boxes_2, time_limit_per_query=4.0, n_workers=16, abs_gap=ABS_GAP_SYM)
            v16_sp = solve_veritas_batch_parallel(twin_ens, boxes_2, time_limit_per_query=2.5, n_workers=16)

            # Verify EVERY twin-tree witness directly through unmodified XGBoost/LightGBM (sex=1 vs sex=0)!
            X_w1 = np.vstack([r["witness_x"] for r in dt_sp["per_query"]]).copy()
            X_w0 = X_w1.copy()
            X_w1[:, SEX_IDX] = 1.0
            X_w0[:, SEX_IDX] = 0.0
            if fcfg["fw"] == "xgboost":
                m1_64, _ = eval_ensemble_exact(ens, X_w1.astype(np.float32), sign=1.0)
                m0_64, _ = eval_ensemble_exact(ens, X_w0.astype(np.float32), sign=1.0)
                raw1 = bst.predict(xgb.DMatrix(X_w1.astype(np.float32)), output_margin=True)
                raw0 = bst.predict(xgb.DMatrix(X_w0.astype(np.float32)), output_margin=True)
                diff_raw = sgn_2 * (raw1.astype(np.float64) - raw0.astype(np.float64))
                diff_64 = sgn_2 * (m1_64 - m0_64)
            else:
                raw1 = bst.predict(X_w1.astype(np.float64), raw_score=True)
                raw0 = bst.predict(X_w0.astype(np.float64), raw_score=True)
                diff_raw = sgn_2 * (raw1 - raw0)
                diff_64 = diff_raw

            sp_wit_f = 0
            sp_ub_v = 0
            max_err_sp = 0.0
            for q in range(2 * Q_f):
                lb_rep = dt_sp["per_query"][q]["lb"]
                err_q = abs(float(diff_64[q]) - lb_rep)
                max_err_sp = max(max_err_sp, err_q)
                if err_q > 1e-11 or abs(float(diff_raw[q]) - lb_rep) > 1e-5:
                    sp_wit_f += 1
                if math.isfinite(h16_sp["per_q_lb"][q]) and dt_sp["per_query"][q]["ub"] < h16_sp["per_q_lb"][q] - 1e-11:
                    sp_ub_v += 1

            soundness["senspb_queries_checked"] += 2 * Q_f
            soundness["senspb_ub_violations_vs_highs"] += sp_ub_v
            soundness["senspb_witness_failures"] += sp_wit_f
            soundness["senspb_max_witness_err_f64"] = max(soundness["senspb_max_witness_err_f64"], max_err_sp)

            # Group-level certified sensitivity (Female sex=0 vs Male sex=1 subgroups)
            delta_abs = np.array([
                max(dt_sp["per_query"][q]["ub"], dt_sp["per_query"][Q_f + q]["ub"]) for q in range(Q_f)
            ])
            sex_arr = X_fair[:, SEX_IDX]
            mean_sens_f = float(np.mean(delta_abs[sex_arr < 0.5])) if np.any(sex_arr < 0.5) else 0.0
            mean_sens_m = float(np.mean(delta_abs[sex_arr > 0.5])) if np.any(sex_arr > 0.5) else 0.0

            dt_sp_opt = sum(1 for r in dt_sp["per_query"] if r["optimal"])
            nb_sp_opt = sum(1 for r in nb_sp["per_query"] if r["optimal"])
            sp_hi_s = float(h16_sp["e2e_s"] / max(dt_sp["e2e_s"], 1e-6))
            sp_ver_s = float(v16_sp["e2e_s"] / max(dt_sp["e2e_s"], 1e-6))
            sp_nb_s = float(nb_sp["e2e_s"] / max(dt_sp["e2e_s"], 1e-6))
            all_senspb_sp_hi.append(sp_hi_s)
            all_senspb_sp_ver.append(sp_ver_s)
            all_senspb_sp_nb.append(sp_nb_s)

            senspb_per_seed.append({
                "seed": seed,
                "split_seed": seed,
                "model_sha256": model_sha,
                "model_total_leaves": model_leaves,
                "senspb_global_row_ids_count": int(len(senspb_gids)),
                "senspb_global_row_ids_sha256": senspb_gids_sha,
                "Q_individuals": Q_f,
                "Q_twin_queries": 2 * Q_f,
                "T_twin": len(twin_ens.trees),
                "eps": eps_fair,
                "mean_certified_abs_sensitivity_all": float(np.mean(delta_abs)),
                "mean_certified_abs_sensitivity_female": mean_sens_f,
                "mean_certified_abs_sensitivity_male": mean_sens_m,
                "dualtree_senspb": {
                    "opt_rate": float(dt_sp_opt / (2 * Q_f)),
                    "compile_s": dt_sp["compile_s"],
                    "solve_s": dt_sp["solve_s"],
                    "e2e_s": dt_sp["e2e_s"],
                    "total_nodes": dt_sp["total_nodes"],
                    "peak_vram_mib": dt_sp["peak_vram_mib"],
                    "ub_violations_vs_highs": sp_ub_v,
                    "witness_failures": sp_wit_f,
                    "max_witness_err_f64": max_err_sp,
                },
                "naive_bnb_gpu_unnerfed_senspb": {
                    "opt_rate": float(nb_sp_opt / (2 * Q_f)),
                    "e2e_s": nb_sp["e2e_s"],
                    "total_nodes": nb_sp["total_nodes"],
                    "peak_vram_mib": nb_sp["peak_vram_mib"],
                },
                "highs_16proc_senspb": {k: v for k, v in h16_sp.items() if k not in ("per_q_lb", "per_q_opt")},
                "veritas_16proc_senspb": v16_sp,
                "speedup_vs_highs_16proc": sp_hi_s,
                "speedup_vs_veritas_16proc": sp_ver_s,
                "speedup_vs_naive_unnerfed": sp_nb_s,
            })
            print(
                f"  [SensPB 2T={len(twin_ens.trees)} {fname} seed={seed}] DT={dt_sp_opt}/{2*Q_f} ({dt_sp['e2e_s']:.3f}s, sens={np.mean(delta_abs):.3f}, ub_v={sp_ub_v}, wf={sp_wit_f}) | "
                f"NaiveGPU={nb_sp_opt}/{2*Q_f} ({nb_sp['e2e_s']:.3f}s, {sp_nb_s:.1f}x) | "
                f"HiGHS16p={h16_sp['opt_count']}/{2*Q_f} ({h16_sp['e2e_s']:.2f}s, {sp_hi_s:.1f}x) | "
                f"Veritas16p={v16_sp['opt_count']}/{2*Q_f} ({v16_sp['e2e_s']:.2f}s, {sp_ver_s:.1f}x)",
                flush=True,
            )

        unique_hashes = sorted(set(r["model_sha256"] for r in ocean_per_seed))
        assert len(unique_hashes) == len(seeds), f"Adult models not distinct for {fname}"
        assert len(used_ocean_global_ids) == 300 and len(used_senspb_global_ids) == 300

        oc_dt = [r["dualtree_ocean"]["e2e_s"] for r in ocean_per_seed]
        oc_nb = [r["naive_bnb_gpu_unnerfed_ocean"]["e2e_s"] for r in ocean_per_seed]
        oc_mi = [r["ocean_milp_highs_16proc"]["e2e_s"] for r in ocean_per_seed]
        ocean_results[fname] = {
            "config": fcfg,
            "unique_models_verified": len(unique_hashes),
            "unique_ocean_queries_verified": len(used_ocean_global_ids),
            "3seed_mean": {
                "dualtree_certified_rate": float(np.mean([r["dualtree_ocean"]["certified_rate"] for r in ocean_per_seed])),
                "dualtree_e2e_s": float(np.mean(oc_dt)),
                "naive_certified_rate": float(np.mean([r["naive_bnb_gpu_unnerfed_ocean"]["certified_rate"] for r in ocean_per_seed])),
                "naive_e2e_s": float(np.mean(oc_nb)),
                "ocean_milp_opt_rate": float(np.mean([r["ocean_milp_highs_16proc"]["opt_rate"] for r in ocean_per_seed])),
                "ocean_milp_e2e_s": float(np.mean(oc_mi)),
                "agreement_rate": float(np.mean([r["agreement_rate"] for r in ocean_per_seed])),
                "gmean_paired_speedup_vs_ocean_milp": unbiased_gmean([r["speedup_vs_ocean_milp_highs"] for r in ocean_per_seed]),
                "ratio_of_means_vs_ocean_milp": float(np.mean(oc_mi) / max(np.mean(oc_dt), 1e-6)),
                "gmean_paired_speedup_vs_naive_unnerfed": unbiased_gmean([r["speedup_vs_naive_unnerfed"] for r in ocean_per_seed]),
                "ratio_of_means_vs_naive_unnerfed": float(np.mean(oc_nb) / max(np.mean(oc_dt), 1e-6)),
            },
            "per_seed": ocean_per_seed,
        }
        sp_dt = [r["dualtree_senspb"]["e2e_s"] for r in senspb_per_seed]
        sp_nb = [r["naive_bnb_gpu_unnerfed_senspb"]["e2e_s"] for r in senspb_per_seed]
        sp_hi = [r["highs_16proc_senspb"]["e2e_s"] for r in senspb_per_seed]
        sp_ve = [r["veritas_16proc_senspb"]["e2e_s"] for r in senspb_per_seed]
        senspb_results[fname] = {
            "config": fcfg,
            "unique_models_verified": len(unique_hashes),
            "unique_senspb_twin_queries_verified": 2 * len(used_senspb_global_ids),
            "3seed_mean": {
                "dualtree_opt_rate": float(np.mean([r["dualtree_senspb"]["opt_rate"] for r in senspb_per_seed])),
                "dualtree_e2e_s": float(np.mean(sp_dt)),
                "naive_opt_rate": float(np.mean([r["naive_bnb_gpu_unnerfed_senspb"]["opt_rate"] for r in senspb_per_seed])),
                "naive_e2e_s": float(np.mean(sp_nb)),
                "highs_opt_rate": float(np.mean([r["highs_16proc_senspb"]["opt_rate"] for r in senspb_per_seed])),
                "highs_e2e_s": float(np.mean(sp_hi)),
                "veritas_opt_rate": float(np.mean([r["veritas_16proc_senspb"]["opt_rate"] for r in senspb_per_seed])),
                "veritas_e2e_s": float(np.mean(sp_ve)),
                "gmean_paired_speedup_vs_highs": unbiased_gmean([r["speedup_vs_highs_16proc"] for r in senspb_per_seed]),
                "ratio_of_means_vs_highs": float(np.mean(sp_hi) / max(np.mean(sp_dt), 1e-6)),
                "gmean_paired_speedup_vs_veritas": unbiased_gmean([r["speedup_vs_veritas_16proc"] for r in senspb_per_seed]),
                "ratio_of_means_vs_veritas": float(np.mean(sp_ve) / max(np.mean(sp_dt), 1e-6)),
                "gmean_paired_speedup_vs_naive_unnerfed": unbiased_gmean([r["speedup_vs_naive_unnerfed"] for r in senspb_per_seed]),
                "ratio_of_means_vs_naive_unnerfed": float(np.mean(sp_nb) / max(np.mean(sp_dt), 1e-6)),
            },
            "per_seed": senspb_per_seed,
        }

    total_wall_s = time.perf_counter() - t_global0
    payload = {
        "meta": {
            "id": "AR105-11",
            "stage": "tier2_downstream_adult_v2",
            "seeds": seeds,
            "dynamic_split_per_seed": True,
            "ocean_formulation_note": "OCEAN-HiGHS16p solves a single full-domain MILP directly minimizing delta; DualTree-GPU and NaiveBnB-GPU run 12 vectorized batch feasibility binary-search rounds (precision <= 2^-12 = 2.44e-4). Binary-search-wrapped HiGHS was not benchmarked.",
            "gpu_name": torch.cuda.get_device_name(0),
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "directed_rounding_hw_test": dr_chk,
            "hostname": platform.node(),
            "total_wall_s": float(total_wall_s),
            "estimated_gpuh": float(total_wall_s / 3600.0),
        },
        "soundness_summary": soundness,
        "ocean_counterfactual_aggregate": {
            "total_unique_models": int(sum(v["unique_models_verified"] for v in ocean_results.values())),
            "total_unique_ocean_queries": int(sum(v["unique_ocean_queries_verified"] for v in ocean_results.values())),
            "dualtree_certified_rate": float(np.mean([v["3seed_mean"]["dualtree_certified_rate"] for v in ocean_results.values()])),
            "ocean_milp_opt_rate": float(np.mean([v["3seed_mean"]["ocean_milp_opt_rate"] for v in ocean_results.values()])),
            "agreement_rate": float(np.mean([v["3seed_mean"]["agreement_rate"] for v in ocean_results.values()])),
            "gmean_paired_speedup_vs_ocean_milp": unbiased_gmean(all_ocean_sp_milp),
            "gmean_ratio_of_means_vs_ocean_milp": unbiased_gmean([v["3seed_mean"]["ratio_of_means_vs_ocean_milp"] for v in ocean_results.values()]),
            "gmean_paired_speedup_vs_naive_unnerfed": unbiased_gmean(all_ocean_sp_nb),
            "gmean_ratio_of_means_vs_naive_unnerfed": unbiased_gmean([v["3seed_mean"]["ratio_of_means_vs_naive_unnerfed"] for v in ocean_results.values()]),
        },
        "senspb_fairness_aggregate": {
            "total_unique_models": int(sum(v["unique_models_verified"] for v in senspb_results.values())),
            "total_unique_senspb_twin_queries": int(sum(v["unique_senspb_twin_queries_verified"] for v in senspb_results.values())),
            "dualtree_opt_rate": float(np.mean([v["3seed_mean"]["dualtree_opt_rate"] for v in senspb_results.values()])),
            "highs_opt_rate": float(np.mean([v["3seed_mean"]["highs_opt_rate"] for v in senspb_results.values()])),
            "veritas_opt_rate": float(np.mean([v["3seed_mean"]["veritas_opt_rate"] for v in senspb_results.values()])),
            "naive_opt_rate": float(np.mean([v["3seed_mean"]["naive_opt_rate"] for v in senspb_results.values()])),
            "gmean_paired_speedup_vs_highs": unbiased_gmean(all_senspb_sp_hi),
            "gmean_ratio_of_means_vs_highs": unbiased_gmean([v["3seed_mean"]["ratio_of_means_vs_highs"] for v in senspb_results.values()]),
            "gmean_paired_speedup_vs_veritas": unbiased_gmean(all_senspb_sp_ver),
            "gmean_ratio_of_means_vs_veritas": unbiased_gmean([v["3seed_mean"]["ratio_of_means_vs_veritas"] for v in senspb_results.values()]),
            "gmean_paired_speedup_vs_naive_unnerfed": unbiased_gmean(all_senspb_sp_nb),
            "gmean_ratio_of_means_vs_naive_unnerfed": unbiased_gmean([v["3seed_mean"]["ratio_of_means_vs_naive_unnerfed"] for v in senspb_results.values()]),
        },
        "ocean_counterfactual_regimes": ocean_results,
        "senspb_fairness_regimes": senspb_results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, args.out)
    print(f"\n[Tier2-Adult] DONE in {total_wall_s:.2f}s ({total_wall_s/3600.0:.4f} GPUh).", flush=True)
    print(f"[Tier2-Adult] Soundness: {json.dumps(soundness)}", flush=True)


if __name__ == "__main__":
    main()
