"""Stage-0b Part 1: Large-Scale Held-Out ICML'26 R-FairSC & FairGNN Benchmarks.

Strict protocol (H1 + H2 + G12 + G25 + G29):
  - Held-out large-scale public graphs (n = 18.9k .. 67.8k):
      Bail (18,876, m=2), Deezer (28,281, m=2), Credit (29,460, m=3),
      Diabetes (30,689, m=2), Pokec-z (~66k, m=2), Pokec-n (~65k, m=2)
  - Disjoint holdout_seeds = [101, 102, 103, 104, 105] (Stage-0a used [0..4])
  - Single locked default beta = 2.0 (zero per-dataset tuning; Pareto sweep beta in
    {0.5, 1, 2, 5, 10} used solely for 2D Pareto HV alongside Whiten/CrossRew sweeps)
  - [H1] Symmetric Guard Parity: EVERY method (Whiten-H, Whiten-Y, Whiten+Procrustes,
    CrossRew5, DiagOnly, EquiFairSC-Y, EquiFairSC-H) evaluated BOTH Pure Unguarded
    AND Symmetrically Guarded with the identical zero-label observable Pareto guard!
  - [H2] Exact wall-clock timing breakdown: t_eig_k, t_eig_r, t_equifair_opt,
    opt_overhead_over_eig_r_pct (< 25% target), and official GPU R-FairSC (strict FP32).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
import torch

from datasets import FairGraph, _finalize_graph, load_fnm_graph
from stage0a_solvers import (
    apply_group_whitening,
    build_group_matrices,
    cluster_kmeans,
    compute_geli,
    compute_pareto_hv,
    enforce_strict_fp32,
    first_order_violation,
    reweight_cross_edges,
    run_upstream_rfairsc,
    solve_equifairsc_h,
    solve_equifairsc_y,
)


def fast_evaluate_partition(
    W: sp.csr_matrix,
    deg: np.ndarray,
    groups: np.ndarray,
    m: int,
    p_card: np.ndarray,
    labels: np.ndarray,
    k: int,
) -> Dict[str, float]:
    """O(|E|) vectorized exact Ncut, RatioCut, minBal, avgBal (NIPS & ICML) for large n."""
    n = W.shape[0]
    labels = np.asarray(labels, dtype=np.int64)
    S = sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n), labels)), shape=(n, k))
    sizes = np.asarray(S.sum(axis=0)).ravel()
    vols = np.asarray(deg @ S).ravel()
    WS = W @ S
    assocs = np.asarray(S.multiply(WS).sum(axis=0)).ravel()
    cuts = vols - assocs

    valid = sizes > 0
    ncut = float(np.sum(cuts[valid] / np.maximum(vols[valid], 1e-12)))
    rcut = float(np.sum(cuts[valid] / sizes[valid]))

    # Group counts per cluster [m, k]
    G_ind = sp.csr_matrix((np.ones(n, dtype=np.float64), (groups, np.arange(n))), shape=(m, n))
    cnts = (G_ind @ S).toarray()  # [m, k]

    prop_bals = np.zeros(k, dtype=np.float64)
    icml_bals = np.zeros(k, dtype=np.float64)
    for c in range(k):
        if sizes[c] > 0 and np.all(cnts[:, c] > 0):
            r_c = cnts[:, c] / sizes[c]
            prop_bals[c] = float(np.min(np.minimum(r_c / p_card, p_card / r_c)))
            icml_bals[c] = float(np.min(cnts[:, c]) / np.max(cnts[:, c]))

    return {
        "minBal": float(np.min(prop_bals)),
        "avgBal": float(np.mean(prop_bals)),
        "minBal_icml": float(np.min(icml_bals)),
        "avgBal_icml": float(np.mean(icml_bals)),
        "Ncut": ncut,
        "RatioCut": rcut,
        "nonempty_k": float(np.sum(valid)),
    }


def apply_symmetric_observable_guard(
    W: sp.csr_matrix,
    deg: np.ndarray,
    groups: np.ndarray,
    m: int,
    p_card: np.ndarray,
    k: int,
    labels_fsc: np.ndarray,
    labels_cand: np.ndarray,
    tau_clean: float = 0.90,
) -> Tuple[np.ndarray, bool]:
    """Zero-label-leakage observable (minBal, Ncut) Pareto guard applied SYMMETRICALLY to every arm."""
    mf = fast_evaluate_partition(W, deg, groups, m, p_card, labels_fsc, k)
    mc = fast_evaluate_partition(W, deg, groups, m, p_card, labels_cand, k)
    if mf["minBal"] >= tau_clean:
        return labels_fsc, True
    if mc["minBal"] <= mf["minBal"] + 1e-4 and mc["Ncut"] >= mf["Ncut"] - 1e-4:
        return labels_fsc, True
    if mc["minBal"] <= mf["minBal"] + 1e-4 and mc["avgBal"] <= mf["avgBal"] + 1e-4:
        return labels_fsc, True
    return labels_cand, False


def avg_metrics(ms: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ms[0].keys()
    out: Dict[str, float] = {}
    for k in keys:
        vals = [m[k] for m in ms]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    return out


def bootstrap_ci_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 101) -> Dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    if np.all(np.abs(diff) < 1e-12):
        p_val = 1.0
    else:
        try:
            p_val = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p_val = 1.0
    return {
        "n_pairs": int(n),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": float(np.mean(diff)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "wilcoxon_p": p_val,
        "wins": int(np.sum(diff > 1e-6)),
        "ties": int(np.sum(np.abs(diff) <= 1e-6)),
        "losses": int(np.sum(diff < -1e-6)),
    }


def compute_sparse_sc_basis(W: sp.csr_matrix, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    n = W.shape[0]
    deg = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)
    d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_is = sp.diags(d_is)
    L_sym = sp.eye(n, format="csr") - (D_is @ W @ D_is)
    L_sym = 0.5 * (L_sym + L_sym.T)
    tol = 1e-5 if n > 10000 else 1e-7
    evals, evecs = eigsh(L_sym, k=k, which="SA", tol=tol, maxiter=5000, ncv=min(n - 1, max(3 * k + 10, 35)))
    order = np.argsort(evals)
    evals, evecs = evals[order], evecs[:, order]
    return evals, evecs, d_is[:, None] * evecs, time.perf_counter() - t0


def compute_sparse_fairsc_basis(
    W: sp.csr_matrix, groups: np.ndarray, m: int, r: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Sparse O(|E| r) projected eigensolve for FairSC / s-FairSC (FP64)."""
    t0 = time.perf_counter()
    n = W.shape[0]
    deg, F, _, _, _ = build_group_matrices(W, groups, m)
    d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    D_is = sp.diags(d_is)
    L_sym = sp.eye(n, format="csr") - (D_is @ W @ D_is)
    L_sym = 0.5 * (L_sym + L_sym.T)

    C = d_is[:, None] * F
    U_C, _ = np.linalg.qr(C, mode="reduced")
    sigma = 3.0

    def matvec(v: np.ndarray) -> np.ndarray:
        pc = U_C @ (U_C.T @ v)
        vp = v - pc
        lv = L_sym @ vp
        lvp = lv - U_C @ (U_C.T @ lv)
        return lvp + sigma * pc

    op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
    tol = 1e-5 if n > 10000 else 1e-7
    ncv = min(n - 1, max(2 * r + 10, 40))
    evals, Y_r = eigsh(op, k=r, which="SA", tol=tol, maxiter=6000, ncv=ncv)
    order = np.argsort(evals)
    evals, Y_r = evals[order], Y_r[:, order]
    Y_r = Y_r - U_C @ (U_C.T @ Y_r)
    Y_r, _ = np.linalg.qr(Y_r, mode="reduced")
    return evals, Y_r, d_is[:, None] * Y_r, time.perf_counter() - t0


def load_large_heldout_graphs(upstream_root: Path) -> List[FairGraph]:
    import importlib.util

    rfair_root = upstream_root / "R-FairSC"

    def _load_rf_mod(name: str, rel_path: str):
        spec = importlib.util.spec_from_file_location(name, str(rfair_root / rel_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    cwd_old = os.getcwd()
    os.chdir(rfair_root)
    load_bail_dataset = _load_rf_mod("rf_bail", "datasets/bail.py").load_bail_dataset
    load_credit_dataset = _load_rf_mod("rf_credit", "datasets/credit.py").load_credit_dataset
    load_diabetes_dataset = _load_rf_mod("rf_diabetes", "datasets/diabetes.py").load_diabetes_dataset

    graphs: List[FairGraph] = []

    def from_rfair(name: str, ds_obj) -> FairGraph:
        W = ds_obj.adjacency.tocsr().astype(np.float64)
        W.data[:] = 1.0
        W.setdiag(0.0)
        W.eliminate_zeros()
        W = ((W + W.T) > 0).astype(np.float64).tocsr()
        g = np.argmax(ds_obj.group_indicator, axis=1).astype(np.int64)
        m = int(ds_obj.group_indicator.shape[1])
        r, c = W.nonzero()
        up = r < c
        hom = float(np.mean(g[r[up]] == g[c[up]]))
        cnts = [int(np.sum(g == s)) for s in range(m)]
        return FairGraph(name=name, W=W, groups=g, n=W.shape[0], m=m, num_edges=int(up.sum()), homophily=hom, group_counts=cnts)

    graphs.append(from_rfair("Bail", load_bail_dataset()))
    graphs.append(load_fnm_graph(upstream_root, "deezer", "Deezer"))
    graphs.append(from_rfair("Credit", load_credit_dataset()))
    graphs.append(from_rfair("Diabetes", load_diabetes_dataset()))
    os.chdir(cwd_old)

    # Pokec-z and Pokec-n (FairGNN, sensitive=region)
    pdir = upstream_root / "FairGNN" / "dataset" / "pokec"
    for pname, csvf, edgef in [
        ("Pokec_z", "region_job.csv", "region_job_relationship.txt"),
        ("Pokec_n", "region_job_2.csv", "region_job_2_relationship.txt"),
    ]:
        df = pd.read_csv(pdir / csvf, usecols=["user_id", "region"])
        gmap = dict(zip(df["user_id"].astype(int), df["region"].astype(int)))
        edges_df = pd.read_csv(pdir / edgef, sep="\t", header=None, names=["u", "v"])
        G = nx.Graph()
        G.add_nodes_from(gmap.keys())
        u_arr = edges_df["u"].to_numpy(dtype=np.int64)
        v_arr = edges_df["v"].to_numpy(dtype=np.int64)
        mask = np.isin(u_arr, list(gmap.keys())) & np.isin(v_arr, list(gmap.keys())) & (u_arr != v_arr)
        G.add_edges_from(zip(u_arr[mask].tolist(), v_arr[mask].tolist()))
        graphs.append(_finalize_graph(pname, G, gmap))

    return graphs


def run_large_instance(
    g: FairGraph, k: int, seeds: List[int], upstream_root: Path
) -> Dict[str, Any]:
    deg, F, _, p_card, p_vol = build_group_matrices(g.W, g.groups, g.m)
    d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))

    # Measure top-k baseline sparse eigensolve time vs top-r EquiFairSC basis time
    _, Y_sc, H_sc, t_sc = compute_sparse_sc_basis(g.W, k)
    _, _, _, t_eig_k = compute_sparse_fairsc_basis(g.W, g.groups, g.m, r=k)

    # Adaptive zero-label residual-GELI horizon (cap r_max=64 on n>40k to stay fast in CPU ARPACK)
    r_lim = 64 if g.n > 40000 else 128
    r0 = min(r_lim, max(4 * k, 12 * g.m, 32))
    evals, Y_r, H_r, t_eig_r = compute_sparse_fairsc_basis(g.W, g.groups, g.m, r=r0)
    Y_fsc, H_fsc = Y_r[:, :k], H_r[:, :k]

    Y_probe, _, info_probe = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0)
    r_used = r0
    r_expanded = False
    if info_probe["final_geli_y"] > 0.10 and r0 < r_lim:
        r_new = min(r_lim, 2 * r0)
        evals, Y_r, H_r, t_eig_r2 = compute_sparse_fairsc_basis(g.W, g.groups, g.m, r=r_new)
        t_eig_r += t_eig_r2
        r_used = r_new
        r_expanded = True

    fsc_lbls = [cluster_kmeans(H_fsc, k, s, njw=True) for s in seeds]
    methods: Dict[str, Any] = {}

    def eval_arm(
        name: str,
        H_emb: np.ndarray,
        Y_emb: np.ndarray,
        extra: Optional[Dict[str, Any]] = None,
        add_sym_guard: bool = False,
    ) -> None:
        lbls = [cluster_kmeans(H_emb, k, s, njw=True) for s in seeds]
        ms = [fast_evaluate_partition(g.W, deg, g.groups, g.m, p_card, l, k) for l in lbls]
        gy = compute_geli(Y_emb, g.groups, g.m, p_vol)
        gh = compute_geli(H_emb, g.groups, g.m, p_card)
        rec: Dict[str, Any] = {
            "njw": avg_metrics(ms),
            "GELI_Y": gy["GELI"], "GELI_Y_diag": gy["GELI_diag"], "GELI_Y_off": gy["GELI_off"],
            "GELI_H": gh["GELI"], "GELI_H_diag": gh["GELI_diag"], "GELI_H_off": gh["GELI_off"],
            "first_order_viol": first_order_violation(H_emb, F),
        }
        if extra:
            rec.update(extra)
        methods[name] = rec

        if add_sym_guard:
            glbls, fbs = [], []
            for si, l in enumerate(lbls):
                gl, fb = apply_symmetric_observable_guard(g.W, deg, g.groups, g.m, p_card, k, fsc_lbls[si], l)
                glbls.append(gl); fbs.append(fb)
            ms_g = [fast_evaluate_partition(g.W, deg, g.groups, g.m, p_card, l, k) for l in glbls]
            methods[f"{name}_SymGuard"] = {
                "njw": avg_metrics(ms_g),
                "fallback_rate": float(np.mean(fbs)),
            }

    eval_arm("SC", H_sc, Y_sc, {"wall_s": t_sc})
    eval_arm("FairSC", H_fsc, Y_fsc, {"t_eig_k": t_eig_k, "t_eig_r": t_eig_r})

    # Official GPU R-FairSC (ICML'26, strict FP32) — both unscaled F^T Y=0 & deg-scaled (D^{-1/2}F)^T Y=0
    for deg_sc, mname in [(False, "RFairSC_official_unscaled"), (True, "RFairSC_deg_scaled")]:
        try:
            lbl_r, viol_r, t_r = run_upstream_rfairsc(upstream_root, g.W, g.groups, g.m, k, seed=seeds[0], degree_scaled=deg_sc)
            methods[mname] = {
                "njw": fast_evaluate_partition(g.W, deg, g.groups, g.m, p_card, lbl_r, k),
                "first_order_viol": viol_r,
                "wall_s": t_r,
            }
        except Exception as e:
            methods[mname] = {"error": str(e)}

    # [H1] Symmetric Steelmen: 3-line Whiten-H, 3-line Whiten-Y, 5-line + Procrustes (eps sweep for HV)
    wh_pts, wy_pts = [], []
    for eps in (1e-6, 1e-4, 1e-2, 1e-1):
        etag = f"e{int(round(-math.log10(eps)))}"
        is_def = (eps == 1e-4)
        H_wh = apply_group_whitening(H_fsc, g.groups, g.m, mode="whiten_h", eps=eps)
        eval_arm(f"WhitenH_FairSC_{etag}", H_wh, np.sqrt(deg)[:, None] * H_wh, add_sym_guard=is_def)
        wh_pts.append((methods[f"WhitenH_FairSC_{etag}"]["njw"]["minBal"], methods[f"WhitenH_FairSC_{etag}"]["njw"]["Ncut"]))

        Y_wy = apply_group_whitening(Y_fsc, g.groups, g.m, mode="whiten_y", eps=eps, deg=deg)
        eval_arm(f"WhitenY_FairSC_{etag}", d_is[:, None] * Y_wy, Y_wy, add_sym_guard=is_def)
        wy_pts.append((methods[f"WhitenY_FairSC_{etag}"]["njw"]["minBal"], methods[f"WhitenY_FairSC_{etag}"]["njw"]["Ncut"]))

    H_wh_p = apply_group_whitening(H_fsc, g.groups, g.m, mode="whiten_h_procrustes", eps=1e-4, W=g.W)
    eval_arm("WhitenH_Procrustes_FairSC", H_wh_p, np.sqrt(deg)[:, None] * H_wh_p, add_sym_guard=True)
    wh_pts.append((methods["WhitenH_Procrustes_FairSC"]["njw"]["minBal"], methods["WhitenH_Procrustes_FairSC"]["njw"]["Ncut"]))

    Y_wy_p = apply_group_whitening(Y_fsc, g.groups, g.m, mode="whiten_y_procrustes", eps=1e-4, W=g.W, deg=deg)
    eval_arm("WhitenY_Procrustes_FairSC", d_is[:, None] * Y_wy_p, Y_wy_p, add_sym_guard=True)
    wy_pts.append((methods["WhitenY_Procrustes_FairSC"]["njw"]["minBal"], methods["WhitenY_Procrustes_FairSC"]["njw"]["Ncut"]))

    # CrossRew(gamma in {2, 5, 10}) + FairSC evaluated on ORIGINAL W
    cr_pts = [(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])]
    for gamma in (2.0, 5.0, 10.0):
        W_rw = reweight_cross_edges(g.W, g.groups, gamma=gamma)
        _, Y_rw, H_rw, t_rw = compute_sparse_fairsc_basis(W_rw, g.groups, g.m, r=k)
        eval_arm(f"CrossRew_{int(gamma)}_FairSC", H_rw, Y_rw, {"wall_s": t_rw}, add_sym_guard=(gamma == 5.0))
        cr_pts.append((methods[f"CrossRew_{int(gamma)}_FairSC"]["njw"]["minBal"], methods[f"CrossRew_{int(gamma)}_FairSC"]["njw"]["Ncut"]))

    # Ablation: Y-DiagOnly (beta=2.0)
    Y_diag, _, info_d = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0, diag_only=True)
    eval_arm("Abl_Y_DiagOnly_b2", d_is[:, None] * Y_diag, Y_diag, info_d, add_sym_guard=True)

    # OURS: EquiFairSC-Y & EquiFairSC-H (locked beta=2.0 + Pareto sweep 0.5..10)
    eqy_pts = [(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])]
    eqh_pts = [(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])]
    opt_y_b2_s, opt_h_b2_s = 0.0, 0.0
    for beta in (0.5, 1.0, 2.0, 5.0, 10.0):
        btag = str(beta).replace(".", "p")
        is_def = abs(beta - 2.0) < 1e-9

        Y_eq, _, info_y = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=beta)
        eval_arm(f"EquiFairSC_Y_b{btag}", d_is[:, None] * Y_eq, Y_eq, info_y, add_sym_guard=is_def)
        eqy_pts.append((methods[f"EquiFairSC_Y_b{btag}"]["njw"]["minBal"], methods[f"EquiFairSC_Y_b{btag}"]["njw"]["Ncut"]))
        if is_def:
            opt_y_b2_s = float(info_y["opt_s"])

        Y_eh, H_eh, info_h = solve_equifairsc_h(evals, Y_r, H_r, g.groups, g.m, p_card, k, beta=beta)
        eval_arm(f"EquiFairSC_H_b{btag}", H_eh, Y_eh, info_h, add_sym_guard=is_def)
        eqh_pts.append((methods[f"EquiFairSC_H_b{btag}"]["njw"]["minBal"], methods[f"EquiFairSC_H_b{btag}"]["njw"]["Ncut"]))
        if is_def:
            opt_h_b2_s = float(info_h["opt_s"])

    all_nc = [p[1] for pts in (wh_pts, wy_pts, cr_pts, eqy_pts, eqh_pts) for p in pts]
    nc_min, nc_max = min(all_nc) * 0.95, max(all_nc) * 1.05
    pareto_hv = {
        "FairSC_single": compute_pareto_hv([(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])], nc_max, nc_min),
        "WhitenH_family": compute_pareto_hv(wh_pts, nc_max, nc_min),
        "WhitenY_family": compute_pareto_hv(wy_pts, nc_max, nc_min),
        "CrossRew_family": compute_pareto_hv(cr_pts, nc_max, nc_min),
        "EquiFairSC_Y_family": compute_pareto_hv(eqy_pts, nc_max, nc_min),
        "EquiFairSC_H_family": compute_pareto_hv(eqh_pts, nc_max, nc_min),
    }

    overhead_y_pct = 100.0 * opt_y_b2_s / max(t_eig_r, 1e-6)
    overhead_h_pct = 100.0 * opt_h_b2_s / max(t_eig_r, 1e-6)
    stratum = "collapsed_main" if (methods["FairSC"]["GELI_Y"] >= 0.25 or methods["FairSC"]["njw"]["minBal"] < 0.30) else "high_baseline_guardrail"

    return {
        "graph": g.name, "n": g.n, "m": g.m, "num_edges": g.num_edges, "homophily": g.homophily,
        "group_counts": g.group_counts, "k": k, "r0": r0, "r_used": r_used, "r_expanded": r_expanded,
        "stratum": stratum,
        "timing": {
            "t_eig_k_s": t_eig_k,
            "t_eig_r_s": t_eig_r,
            "t_equifair_y_opt_s": opt_y_b2_s,
            "t_equifair_h_opt_s": opt_h_b2_s,
            "opt_y_overhead_over_eig_r_pct": overhead_y_pct,
            "opt_h_overhead_over_eig_r_pct": overhead_h_pct,
            "t_rfairsc_unscaled_s": methods.get("RFairSC_official_unscaled", {}).get("wall_s", None),
        },
        "methods": methods,
        "pareto_hv": pareto_hv,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    enforce_strict_fp32()
    t_start = time.perf_counter()
    holdout_seeds = [101, 102, 103, 104, 105]  # Strictly disjoint from Stage-0a probe_seeds [0..4]

    print("=== Loading 6 Large-Scale Held-Out Public Benchmarks (n = 18.9k .. 67k) ===")
    graphs = load_large_heldout_graphs(args.upstream_root)
    for g in graphs:
        print(f"  {g.name:10s}: n={g.n:6d}, |E|={g.num_edges:7d}, m={g.m}, hom={g.homophily:.3f}, counts={g.group_counts}")

    runs = []
    for g in graphs:
        for k in (5, 10):
            res = run_large_instance(g, k=k, seeds=holdout_seeds, upstream_root=args.upstream_root)
            runs.append(res)
            m = res["methods"]
            tm = res["timing"]
            hv = res["pareto_hv"]
            rf_mb = m["RFairSC_official_unscaled"]["njw"]["minBal"] if "njw" in m.get("RFairSC_official_unscaled", {}) else -1.0
            print(
                f"  [{res['stratum'][:4]}] {g.name:8s} k={k:2d} (r={res['r_used']:2d}, ovh={tm['opt_y_overhead_over_eig_r_pct']:.2f}%, t_r={tm['t_eig_r_s']:.1f}s, t_opt={tm['t_equifair_y_opt_s']:.2f}s) | "
                f"FSC:{m['FairSC']['njw']['minBal']:.3f}/{m['FairSC']['njw']['Ncut']:.2f} RFSC:{rf_mb:.3f} | "
                f"WhH:{m['WhitenH_FairSC_e4']['njw']['minBal']:.3f}/{m['WhitenH_FairSC_e4']['njw']['Ncut']:.2f} | "
                f"WhY:{m['WhitenY_FairSC_e4']['njw']['minBal']:.3f}/{m['WhitenY_FairSC_e4']['njw']['Ncut']:.2f} | "
                f"CR5:{m['CrossRew_5_FairSC']['njw']['minBal']:.3f}/{m['CrossRew_5_FairSC']['njw']['Ncut']:.2f} | "
                f"Diag:{m['Abl_Y_DiagOnly_b2']['njw']['minBal']:.3f} | "
                f"EqY2:{m['EquiFairSC_Y_b2p0']['njw']['minBal']:.3f}/{m['EquiFairSC_Y_b2p0']['njw']['Ncut']:.2f} | "
                f"EqH2:{m['EquiFairSC_H_b2p0']['njw']['minBal']:.3f}/{m['EquiFairSC_H_b2p0']['njw']['Ncut']:.2f} | "
                f"HV(Y/H/WhH/WhY/CR)={hv['EquiFairSC_Y_family']:.2f}/{hv['EquiFairSC_H_family']:.2f}/{hv['WhitenH_family']:.2f}/{hv['WhitenY_family']:.2f}/{hv['CrossRew_family']:.2f}"
            )

    # Large-scale GELI zero-label diagnostic across all 12 held-out instances
    y_col = np.array([1 if r["methods"]["FairSC"]["njw"]["minBal"] < 0.30 else 0 for r in runs])
    avgb = np.array([r["methods"]["FairSC"]["njw"]["avgBal"] for r in runs])
    geli_large = {"n_instances": len(runs), "n_collapsed": int(y_col.sum())}
    for feat, getter in [
        ("GELI_H", lambda r: r["methods"]["FairSC"]["GELI_H"]),
        ("GELI_Y", lambda r: r["methods"]["FairSC"]["GELI_Y"]),
        ("GELI_Y_diag", lambda r: r["methods"]["FairSC"]["GELI_Y_diag"]),
        ("homophily", lambda r: r["homophily"]),
    ]:
        vals = np.array([getter(r) for r in runs])
        auroc = float(roc_auc_score(y_col, vals)) if len(np.unique(y_col)) > 1 else 0.5
        sp_r = spearmanr(vals, avgb)
        geli_large[feat] = {"auroc_lt030": auroc, "spearman_avgBal": float(sp_r.statistic), "p": float(sp_r.pvalue)}

    # G25 Stratified + Symmetric Guard Summaries
    def summarize(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        if not rows:
            return {"stratum": label, "n_settings": 0}
        keys = [
            "SC", "FairSC", "RFairSC_official_unscaled", "RFairSC_deg_scaled",
            "WhitenH_FairSC_e4", "WhitenH_FairSC_e4_SymGuard",
            "WhitenY_FairSC_e4", "WhitenY_FairSC_e4_SymGuard",
            "WhitenH_Procrustes_FairSC", "WhitenH_Procrustes_FairSC_SymGuard",
            "WhitenY_Procrustes_FairSC", "WhitenY_Procrustes_FairSC_SymGuard",
            "CrossRew_5_FairSC", "CrossRew_5_FairSC_SymGuard",
            "Abl_Y_DiagOnly_b2", "Abl_Y_DiagOnly_b2_SymGuard",
            "EquiFairSC_Y_b2p0", "EquiFairSC_Y_b2p0_SymGuard",
            "EquiFairSC_H_b2p0", "EquiFairSC_H_b2p0_SymGuard",
        ]
        tbl = {}
        for mk in keys:
            val = [r for r in rows if mk in r["methods"] and "njw" in r["methods"][mk]]
            if val:
                tbl[mk] = {
                    "n_settings": len(val),
                    "mean_minBal": float(np.mean([r["methods"][mk]["njw"]["minBal"] for r in val])),
                    "mean_avgBal": float(np.mean([r["methods"][mk]["njw"]["avgBal"] for r in val])),
                    "mean_Ncut": float(np.mean([r["methods"][mk]["njw"]["Ncut"] for r in val])),
                    "zero_collapse_cnt": int(np.sum([r["methods"][mk]["njw"]["minBal"] < 0.01 for r in val])),
                }
        hv_m = {hk: float(np.mean([r["pareto_hv"][hk] for r in rows])) for hk in rows[0]["pareto_hv"]}
        timing_m = {
            "mean_t_eig_r_s": float(np.mean([r["timing"]["t_eig_r_s"] for r in rows])),
            "mean_t_equifair_y_opt_s": float(np.mean([r["timing"]["t_equifair_y_opt_s"] for r in rows])),
            "mean_opt_y_overhead_pct": float(np.mean([r["timing"]["opt_y_overhead_over_eig_r_pct"] for r in rows])),
            "max_opt_y_overhead_pct": float(np.max([r["timing"]["opt_y_overhead_over_eig_r_pct"] for r in rows])),
            "mean_opt_h_overhead_pct": float(np.mean([r["timing"]["opt_h_overhead_over_eig_r_pct"] for r in rows])),
        }
        return {"stratum": label, "n_settings": len(rows), "methods": tbl, "pareto_hv_mean": hv_m, "timing": timing_m}

    collapsed = [r for r in runs if r["stratum"] == "collapsed_main"]
    guardrail = [r for r in runs if r["stratum"] == "high_baseline_guardrail"]

    total_s = time.perf_counter() - t_start
    payload = {
        "meta": {
            "stage": "Stage-0b_part1_large_graphs",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "strict_fp32_allow_tf32": False,
            "outer_eigensolve_dtype": "float64",
            "holdout_seeds": holdout_seeds,
            "locked_default_beta": 2.0,
            "total_wall_s": float(total_s),
            "gpu_hours": float(total_s / 3600.0),
        },
        "geli_large_diagnostic": geli_large,
        "summary_all_12": summarize(runs, "all_large_12_settings"),
        "summary_collapsed": summarize(collapsed, "large_collapsed_main"),
        "summary_guardrail": summarize(guardrail, "large_high_baseline_guardrail"),
        "runs": runs,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_p = args.out_dir / "stage0b_large_graphs.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== STAGE-0B PART 1 LARGE-SCALE SUMMARY ===")
    print("GELI Large Diagnostic:", json.dumps(geli_large, indent=2))
    for blk in (payload["summary_collapsed"], payload["summary_guardrail"], payload["summary_all_12"]):
        if blk["n_settings"] == 0:
            continue
        print(f"\n--- {blk['stratum']} (n={blk['n_settings']}) ---")
        for mk, mv in blk["methods"].items():
            print(f"  {mk:36s}: minBal={mv['mean_minBal']:.3f} avgBal={mv['mean_avgBal']:.3f} Ncut={mv['mean_Ncut']:.3f}")
        print("  Pareto HV:", {k: round(v, 3) for k, v in blk["pareto_hv_mean"].items()})
        print("  Timing:", {k: round(v, 3) for k, v in blk["timing"].items()})
    print(f"\nSaved {out_p} in {total_s:.1f}s ({total_s/3600:.4f} GPUh)")


if __name__ == "__main__":
    main()
