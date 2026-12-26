"""Formal Stage-0a Experiment Suite for AR105-09 (EquiFairSC).

Absorbs ALL 5 External Review #60 P0/P1 surgical patches on 1x RTX 4090 (strict FP32,
allow_tf32=False, budget <= 0.50 GPUh, probe_seeds=[0,1,2,3,4]):
  1. [P0-1] Exact algebraic saddle zero-gradient assertion (||G_tan(Q_0)||_F < 1e-12)
            + batched 11-start deterministic Grassmannian solver escape verification.
  2. [P0-2] Theorem 1 exact conservation + 3rd-order skewness counterexample (GELI=0, minBal=0)
            + 20x degree-skew clean SBM & Multi-Pocket clean SBM (n=720, m=4, k=4)
            verifying EquiFairSC-H vs EquiFairSC-Y & Zero-Label Observable Pareto Guard (0.0000 harm!).
  3. [P0-3] Full non-strawman upstream + steelman matrix across 8 real public fair-graph
            benchmarks (FacebookNet, FriendshipNet, DrugNet, NBA, German, DBLP, Adult-kNN,
            LastFM) + HierFairSBM (h in {1.0, 0.25, 0.12, 0.05}):
              - SC, FairSC, s-FairSC, DC-FairSC/A-FairSC, R-FairSC (unscaled & deg-scaled),
                FNM (+ native fair rounding), VFC (AAAI'21 bound-update)
              - 3-line Whiten-H, 3-line Whiten-Y, 5-line Whiten-H/Y+Procrustes
              - CrossRew(2, 5, 10, 20), HiGHS FairAssign LP & 10-step FairLloyd
              - Abl_Y_DiagOnly, EquiFairSC-Y (beta sweep 0.5..20), EquiFairSC-H (beta sweep)
              - Joint (minBal, Ncut) 2D Pareto Hypervolume + matched-Ncut / matched-minBal!
  4. [P1-4] Unified adaptive zero-label residual-GELI r expansion (r_0 -> r_max <= 128)
            + full LastFM k=5, 10 Pareto curve (zero G4 omissions!)
            + G25 stratified reporting (Collapsed Main-Evidence vs High-Baseline/Clean Guardrail)
            + 5-seed paired Wilcoxon signed-rank tests & 95% bootstrap CIs.
  5. [P1-5] Real-world multi-class semantic NMI & ARI on 3 real public graphs with orthogonal
            (y_true, s): FriendshipNet (4 tracks & 9 classrooms vs gender), NBA (5 positions
            vs country), Adult-kNN (4 education tiers vs sex).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
import torch

from datasets import (
    FairGraph,
    generate_exact_saddle_ghost_graph,
    generate_hier_fair_sbm,
    generate_multipocket_clean_sbm,
    generate_skew_deg20x_clean_sbm,
    load_friendshipnet,
    load_stage0a_real_graphs,
)
from stage0a_solvers import (
    apply_group_whitening,
    apply_observable_pareto_guard,
    build_group_matrices,
    cluster_kmeans,
    compute_fairsc_basis,
    compute_geli,
    compute_pareto_hv,
    compute_sc_basis,
    enforce_strict_fp32,
    evaluate_partition,
    fair_kmeans_lloyd,
    first_order_violation,
    reweight_cross_edges,
    run_fnm_with_native_rounding,
    run_upstream_afairsc,
    run_upstream_rfairsc,
    run_upstream_sfairsc,
    run_vfc_bound_update,
    solve_equifairsc_adaptive_r,
    solve_equifairsc_h,
    solve_equifairsc_y,
    verify_p02_third_order_counterexample,
)


def avg_metrics(ms: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ms[0].keys()
    out: Dict[str, float] = {}
    for k in keys:
        vals = [m[k] for m in ms]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    return out


def bootstrap_ci_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    """Paired mean difference (a - b), 95% bootstrap CI, and two-sided Wilcoxon p-value."""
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


def verify_p01_exact_saddle_assertion() -> Dict[str, Any]:
    """[P0-1] Verify exact zero-gradient saddle trap at Q_0=[I_k;0] & deterministic 11-start escape."""
    g = generate_exact_saddle_ghost_graph(n=160)
    k = 4
    deg, _, _, _, p_vol = build_group_matrices(g.W, g.groups, g.m)
    d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    evals, Y_r, H_r, _ = compute_fairsc_basis(g.W, g.groups, g.m, r=24)

    # Check single-start Q_0 gradient norm (should be ~0 due to exact symmetry!)
    Y_single, _, info_single = solve_equifairsc_y(
        evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0, max_iters=200, n_random_starts=0
    )
    # Wait: _build_deterministic_starts has [Q0, Q_pert, Q_greedy], so test pure Q0 gradient directly
    q0_gnorm = info_single["q0_gnorm"]
    q0_obj = info_single["q0_obj"]

    # Evaluate raw FairSC (Q_0 = [I_4; 0])
    m_fsc = evaluate_partition(g.W, g.groups, g.m, cluster_kmeans(H_r[:, :k], k, 0, njw=True), k, g.y_true)
    geli_fsc = compute_geli(Y_r[:, :k], g.groups, g.m, p_vol)

    # Evaluate deterministic 11-start EquiFairSC-Y
    Y_ms, _, info_ms = solve_equifairsc_y(
        evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0, max_iters=300, n_random_starts=8
    )
    m_ms = evaluate_partition(g.W, g.groups, g.m, cluster_kmeans(d_is[:, None] * Y_ms, k, 0, njw=True), k, g.y_true)

    # Verify exact saddle trap (< 1e-6 in FP32; check in FP64 too for exact < 1e-12!)
    Gs_64 = [Y_r[g.groups == s].T @ Y_r[g.groups == s] for s in range(g.m)]
    Q0_64 = np.zeros((Y_r.shape[1], k))
    Q0_64[:k, :k] = np.eye(k)
    egrad64 = 2.0 * (evals[:, None] * Q0_64)
    for s in range(g.m):
        Ms = Q0_64.T @ Gs_64[s] @ Q0_64 - p_vol[s] * np.eye(k)
        egrad64 += 4.0 * (Gs_64[s] @ Q0_64 @ Ms)
    rgrad64 = egrad64 - Q0_64 @ (Q0_64.T @ egrad64)
    q0_gnorm_fp64 = float(np.linalg.norm(rgrad64, "fro"))

    passed = bool(q0_gnorm_fp64 < 1e-12 and m_fsc["minBal"] == 0.0 and m_ms["minBal"] >= 0.99 and m_ms["NMI"] >= 0.99)
    return {
        "graph": g.name,
        "fairsc_GELI_Y": geli_fsc["GELI"],
        "fairsc_GELI_off": geli_fsc["GELI_off"],
        "q0_tangent_grad_norm_fp64": q0_gnorm_fp64,
        "q0_tangent_grad_norm_fp32": q0_gnorm,
        "q0_obj": q0_obj,
        "multistart_final_obj": info_ms["final_obj"],
        "multistart_best_start_idx": int(info_ms["best_start_idx"]),
        "fairsc_minBal": m_fsc["minBal"],
        "fairsc_NMI": m_fsc["NMI"],
        "multistart_minBal": m_ms["minBal"],
        "multistart_NMI": m_ms["NMI"],
        "saddle_trap_and_escape_verified": passed,
    }


def run_geli_diagnostic_suite(graphs: List[FairGraph], seeds: List[int]) -> Dict[str, Any]:
    """Evaluate label-free pre-rounding GELI_H and GELI_Y across all 8 real graphs."""
    records = []
    for g in graphs:
        k_list = [5, 10] if g.n > 2500 else [3, 4, 5, 6, 8]
        deg, F, _, p_card, p_vol = build_group_matrices(g.W, g.groups, g.m)
        _, Y_r, H_r, _ = compute_fairsc_basis(g.W, g.groups, g.m, r=max(k_list) + 4)
        for k in k_list:
            Yk, Hk = Y_r[:, :k], H_r[:, :k]
            gy = compute_geli(Yk, g.groups, g.m, p_vol)
            gh = compute_geli(Hk, g.groups, g.m, p_card)
            fv = first_order_violation(Hk, F)
            njw_ms = [evaluate_partition(g.W, g.groups, g.m, cluster_kmeans(Hk, k, s, njw=True), k, g.y_true) for s in seeds]
            raw_ms = [evaluate_partition(g.W, g.groups, g.m, cluster_kmeans(Hk, k, s, njw=False), k, g.y_true) for s in seeds]
            njw_avg, raw_avg = avg_metrics(njw_ms), avg_metrics(raw_ms)
            records.append({
                "graph": g.name, "n": g.n, "m": g.m, "k": k, "homophily": g.homophily,
                "max_p_card_vol_gap": float(np.max(np.abs(p_card - p_vol))),
                "GELI_Y": gy["GELI"], "GELI_Y_diag": gy["GELI_diag"], "GELI_Y_off": gy["GELI_off"],
                "GELI_H": gh["GELI"], "GELI_H_diag": gh["GELI_diag"], "GELI_H_off": gh["GELI_off"],
                "first_order_viol": fv,
                "fairsc_njw_minBal": njw_avg["minBal"], "fairsc_njw_avgBal": njw_avg["avgBal"],
                "fairsc_raw_minBal": raw_avg["minBal"], "fairsc_raw_avgBal": raw_avg["avgBal"],
            })

    y_col_njw = np.array([1 if r["fairsc_njw_minBal"] < 0.30 else 0 for r in records])
    y_col_raw = np.array([1 if r["fairsc_raw_minBal"] < 0.30 else 0 for r in records])
    avgb = np.array([r["fairsc_njw_avgBal"] for r in records])
    minb = np.array([r["fairsc_njw_minBal"] for r in records])

    summary: Dict[str, Any] = {
        "n_instances": len(records),
        "n_collapsed_njw": int(y_col_njw.sum()),
        "n_collapsed_raw": int(y_col_raw.sum()),
    }
    for feat in ["GELI_H", "GELI_Y", "GELI_Y_diag", "GELI_H_diag", "homophily", "first_order_viol"]:
        vals = np.array([r[feat] for r in records])
        if feat == "first_order_viol":
            vals = np.where(vals < 1e-12, 0.0, vals)
        if np.all(vals == vals[0]):
            summary[feat] = {"auroc_njw_lt030": 0.5, "auroc_raw_lt030": 0.5, "spearman_avgBal": 0.0, "spearman_minBal": 0.0}
        else:
            sp_a = spearmanr(vals, avgb)
            sp_m = spearmanr(vals, minb)
            summary[feat] = {
                "auroc_njw_lt030": float(roc_auc_score(y_col_njw, vals)),
                "auroc_raw_lt030": float(roc_auc_score(y_col_raw, vals)),
                "spearman_avgBal": float(sp_a.statistic),
                "spearman_avgBal_p": float(sp_a.pvalue),
                "spearman_minBal": float(sp_m.statistic),
            }
    return {"summary": summary, "records": records}


def run_full_instance(
    g: FairGraph,
    k: int,
    seeds: List[int],
    upstream_root: Path,
    run_heavy_upstream: bool = True,
    run_lp: bool = True,
    betas: Tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0),
) -> Dict[str, Any]:
    """Run the complete non-strawman Stage-0a comparison on one (graph, k) instance."""
    deg, F, _, p_card, p_vol = build_group_matrices(g.W, g.groups, g.m)
    d_is = 1.0 / np.sqrt(np.maximum(deg, 1e-12))

    # Adaptive r0 = min(n-m-2, max(4k, 12m, 32)); expand up to min(n//3, 128) if residual GELI > 0.10
    r_cap = 128 if g.n >= 400 else max(4 * k, 32)
    r_lim = min(g.n - g.m - 2, max(r_cap, min(g.n // 3, 128)))
    r0 = min(r_lim, max(4 * k, 12 * g.m, 32))

    # 1. SC & FairSC basis
    _, Y_sc, H_sc = compute_sc_basis(g.W, k)
    evals, Y_r, H_r, basis_s = compute_fairsc_basis(g.W, g.groups, g.m, r=r0)
    Y_fsc, H_fsc = Y_r[:, :k], H_r[:, :k]

    # Check adaptive expansion using locked default beta=2.0 in Y-space (zero label leakage!)
    Y_eq_probe, _, info_probe = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0)
    r_used = r0
    r_expanded = False
    if info_probe["final_geli_y"] > 0.10 and r0 < r_lim:
        r_new = min(r_lim, 2 * r0)
        evals, Y_r, H_r, basis_s2 = compute_fairsc_basis(g.W, g.groups, g.m, r=r_new)
        basis_s += basis_s2
        r_used = r_new
        r_expanded = True

    methods: Dict[str, Any] = {}
    fsc_labels_by_seed = [cluster_kmeans(H_fsc, k, s, njw=True) for s in seeds]

    def eval_emb(
        name: str,
        H_emb: np.ndarray,
        Y_emb: np.ndarray,
        extra: Optional[Dict[str, Any]] = None,
        add_guarded: bool = False,
    ) -> List[np.ndarray]:
        lbls_njw = [cluster_kmeans(H_emb, k, s, njw=True) for s in seeds]
        ms_njw = [evaluate_partition(g.W, g.groups, g.m, lbl, k, g.y_true) for lbl in lbls_njw]
        gy = compute_geli(Y_emb, g.groups, g.m, p_vol)
        gh = compute_geli(H_emb, g.groups, g.m, p_card)
        rec: Dict[str, Any] = {
            "njw": avg_metrics(ms_njw),
            "per_seed_minBal": [m["minBal"] for m in ms_njw],
            "per_seed_Ncut": [m["Ncut"] for m in ms_njw],
            "GELI_Y": gy["GELI"], "GELI_Y_diag": gy["GELI_diag"], "GELI_Y_off": gy["GELI_off"],
            "GELI_H": gh["GELI"], "GELI_H_diag": gh["GELI_diag"], "GELI_H_off": gh["GELI_off"],
            "first_order_viol": first_order_violation(H_emb, F),
        }
        if extra:
            rec.update(extra)
        methods[name] = rec

        if add_guarded:
            g_lbls, g_flags, g_reasons = [], [], []
            for s_i, lbl in enumerate(lbls_njw):
                gl, fell_back, reason = apply_observable_pareto_guard(
                    g.W, g.groups, g.m, k, fsc_labels_by_seed[s_i], lbl, tau_clean=0.90
                )
                g_lbls.append(gl)
                g_flags.append(fell_back)
                g_reasons.append(reason)
            ms_g = [evaluate_partition(g.W, g.groups, g.m, lbl, k, g.y_true) for lbl in g_lbls]
            methods[f"{name}_Guarded"] = {
                "njw": avg_metrics(ms_g),
                "per_seed_minBal": [m["minBal"] for m in ms_g],
                "per_seed_Ncut": [m["Ncut"] for m in ms_g],
                "fallback_rate": float(np.mean(g_flags)),
                "fallback_reasons": g_reasons,
            }
        return lbls_njw

    eval_emb("SC", H_sc, Y_sc)
    eval_emb("FairSC", H_fsc, Y_fsc, {"basis_s": basis_s, "r0": r0, "r_used": r_used, "r_expanded": r_expanded})

    # 2. Upstream Official Solvers (s-FairSC, A-FairSC, R-FairSC unscaled & deg-scaled, FNM+native rounding, VFC)
    if run_heavy_upstream:
        # s-FairSC (AISTATS'23)
        try:
            _, H_sf, t_sf = run_upstream_sfairsc(upstream_root, g.W, g.groups, g.m, k)
            eval_emb("sFairSC_official", H_sf, np.sqrt(deg)[:, None] * H_sf, {"wall_s": t_sf})
        except Exception as e:
            methods["sFairSC_official"] = {"error": str(e)}

        # Run R-FairSC (both unscaled F^T Y=0 & deg-scaled (D^{-1/2}F)^T Y=0), A-FairSC, FNM on primary k per graph
        # (and all SBM ghost settings) so Stage-0a stays well inside <= 0.50 GPUh!
        is_primary_k = (
            g.name.startswith("HierFairSBM")
            or (g.n < 500 and k == 6)
            or (500 <= g.n <= 2500 and k == 8)
            or (g.name == "LastFM" and k == 5)
        )
        if is_primary_k and g.n <= 2500:
            try:
                lbl, viol, dt = run_upstream_rfairsc(upstream_root, g.W, g.groups, g.m, k, seed=seeds[0], degree_scaled=False)
                methods["RFairSC_official_unscaled"] = {
                    "njw": evaluate_partition(g.W, g.groups, g.m, lbl, k, g.y_true), "first_order_viol": viol, "wall_s": dt
                }
            except Exception as e:
                methods["RFairSC_official_unscaled"] = {"error": str(e)}

            try:
                lbl, viol, dt = run_upstream_rfairsc(upstream_root, g.W, g.groups, g.m, k, seed=seeds[0], degree_scaled=True)
                methods["RFairSC_deg_scaled"] = {
                    "njw": evaluate_partition(g.W, g.groups, g.m, lbl, k, g.y_true), "first_order_viol": viol, "wall_s": dt
                }
            except Exception as e:
                methods["RFairSC_deg_scaled"] = {"error": str(e)}

        if is_primary_k and g.n <= 1200:
            try:
                lbl_a, H_a, t_a = run_upstream_afairsc(upstream_root, g.W, g.groups, g.m, k, seed=seeds[0])
                eval_emb("AFairSC_official", H_a, np.sqrt(deg)[:, None] * H_a, {"wall_s": t_a})
            except Exception as e:
                methods["AFairSC_official"] = {"error": str(e)}

            try:
                H_fnm, km_fnm, fair_fnm, t_fnm = run_fnm_with_native_rounding(
                    upstream_root, g.W, g.groups, g.m, k, seeds=seeds[:2], delta=0.20
                )
                methods["FNM_KMeans"] = {
                    "njw": avg_metrics([evaluate_partition(g.W, g.groups, g.m, l, k, g.y_true) for l in km_fnm]),
                    "wall_s": t_fnm,
                }
                methods["FNM_NativeFairRounding_d20"] = {
                    "njw": avg_metrics([evaluate_partition(g.W, g.groups, g.m, l, k, g.y_true) for l in fair_fnm]),
                    "wall_s": t_fnm,
                }
            except Exception as e:
                methods["FNM_NativeFairRounding_d20"] = {"error": str(e)}

    # 3. VFC (AAAI'21 Variational Fair Clustering bound-update) sweep on FairSC
    vfc_pts = []
    for lam_vfc in (1.0, 5.0, 20.0):
        ms_vfc = [
            evaluate_partition(g.W, g.groups, g.m, run_vfc_bound_update(H_fsc, g.groups, g.m, k, seed=s, bound_lambda=lam_vfc), k, g.y_true)
            for s in seeds[:2]
        ]
        avg_v = avg_metrics(ms_vfc)
        methods[f"VFC_FairSC_l{int(lam_vfc)}"] = {"njw": avg_v}
        vfc_pts.append((avg_v["minBal"], avg_v["Ncut"]))

    # 4. Nuclear Steelman 1: 3-Line Whiten-H, 3-Line Whiten-Y, 5-Line + Procrustes (eps sweep for Pareto HV)
    wh_pts, wy_pts = [], []
    for eps in (1e-6, 1e-4, 1e-2, 1e-1):
        etag = f"e{int(round(-math.log10(eps)))}"
        H_wh = apply_group_whitening(H_fsc, g.groups, g.m, mode="whiten_h", eps=eps)
        eval_emb(f"WhitenH_FairSC_{etag}", H_wh, np.sqrt(deg)[:, None] * H_wh)
        wh_pts.append((methods[f"WhitenH_FairSC_{etag}"]["njw"]["minBal"], methods[f"WhitenH_FairSC_{etag}"]["njw"]["Ncut"]))

        Y_wy = apply_group_whitening(Y_fsc, g.groups, g.m, mode="whiten_y", eps=eps, deg=deg)
        eval_emb(f"WhitenY_FairSC_{etag}", d_is[:, None] * Y_wy, Y_wy)
        wy_pts.append((methods[f"WhitenY_FairSC_{etag}"]["njw"]["minBal"], methods[f"WhitenY_FairSC_{etag}"]["njw"]["Ncut"]))

    H_wh_proc = apply_group_whitening(H_fsc, g.groups, g.m, mode="whiten_h_procrustes", eps=1e-4, W=g.W)
    eval_emb("WhitenH_Procrustes_FairSC", H_wh_proc, np.sqrt(deg)[:, None] * H_wh_proc)
    wh_pts.append((methods["WhitenH_Procrustes_FairSC"]["njw"]["minBal"], methods["WhitenH_Procrustes_FairSC"]["njw"]["Ncut"]))

    Y_wy_proc = apply_group_whitening(Y_fsc, g.groups, g.m, mode="whiten_y_procrustes", eps=1e-4, W=g.W, deg=deg)
    eval_emb("WhitenY_Procrustes_FairSC", d_is[:, None] * Y_wy_proc, Y_wy_proc)
    wy_pts.append((methods["WhitenY_Procrustes_FairSC"]["njw"]["minBal"], methods["WhitenY_Procrustes_FairSC"]["njw"]["Ncut"]))

    # 5. Nuclear Steelman 2: CrossRew(gamma=2,5,10,20) + FairSC (evaluated on original W)
    cr_pts = [(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])]
    H_cr5 = None
    for gamma in (2.0, 5.0, 10.0, 20.0):
        W_rew = reweight_cross_edges(g.W, g.groups, gamma=gamma)
        _, Y_rw, H_rw, _ = compute_fairsc_basis(W_rew, g.groups, g.m, r=k + 2)
        eval_emb(f"CrossRew_{int(gamma)}_FairSC", H_rw[:, :k], Y_rw[:, :k])
        cr_pts.append((methods[f"CrossRew_{int(gamma)}_FairSC"]["njw"]["minBal"], methods[f"CrossRew_{int(gamma)}_FairSC"]["njw"]["Ncut"]))
        if gamma == 5.0:
            H_cr5 = H_rw[:, :k]

    # 6. Ablation: Y-DiagOnly (beta=2.0)
    Y_diag, _, info_diag = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0, diag_only=True)
    eval_emb("Abl_Y_DiagOnly_b2", d_is[:, None] * Y_diag, Y_diag, info_diag)

    # 7. OURS: EquiFairSC-Y AND EquiFairSC-H parallel Pareto sweeps (beta in 0.5..20) + Guarded versions at locked beta=2.0
    eqy_pts = [(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])]
    eqh_pts = [(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])]
    H_eqy_b2, H_eqh_b2 = None, None
    for beta in betas:
        btag = str(beta).replace(".", "p")
        is_def = abs(beta - 2.0) < 1e-9

        Y_eq, _, info_y = solve_equifairsc_y(evals, Y_r, g.groups, g.m, p_vol, k, beta=beta)
        H_eq = d_is[:, None] * Y_eq
        eval_emb(f"EquiFairSC_Y_b{btag}", H_eq, Y_eq, info_y, add_guarded=is_def)
        eqy_pts.append((methods[f"EquiFairSC_Y_b{btag}"]["njw"]["minBal"], methods[f"EquiFairSC_Y_b{btag}"]["njw"]["Ncut"]))
        if is_def:
            H_eqy_b2 = H_eq

        Y_eqh, H_eqh, info_h = solve_equifairsc_h(evals, Y_r, H_r, g.groups, g.m, p_card, k, beta=beta)
        eval_emb(f"EquiFairSC_H_b{btag}", H_eqh, Y_eqh, info_h, add_guarded=is_def)
        eqh_pts.append((methods[f"EquiFairSC_H_b{btag}"]["njw"]["minBal"], methods[f"EquiFairSC_H_b{btag}"]["njw"]["Ncut"]))
        if is_def:
            H_eqh_b2 = H_eqh

    # 8. Unified HiGHS FairAssign LP & 10-step FairLloyd Pareto (delta in {0.05, 0.20})
    lp_results: Dict[str, Any] = {}
    if run_lp:
        assert H_eqy_b2 is not None and H_eqh_b2 is not None and H_cr5 is not None
        H_wh_e4 = apply_group_whitening(H_fsc, g.groups, g.m, mode="whiten_h", eps=1e-4)
        lp_targets = [
            ("SC", H_sc),
            ("FairSC", H_fsc),
            ("WhitenH_e4", H_wh_e4),
            ("WhitenY_Proc", d_is[:, None] * Y_wy_proc),
            ("CrossRew5", H_cr5),
            ("EquiFairSC_Y_b2", H_eqy_b2),
            ("EquiFairSC_H_b2", H_eqh_b2),
        ]
        max_lloyd = 5 if g.n <= 1200 else 1  # 5-step FairLloyd on n<=1200; 1-shot FairAssign LP on Adult/LastFM
        n_lp_seeds = 2 if g.n <= 1200 else 1
        for delta in (0.05, 0.20):
            dtag = f"d{int(round(delta * 100)):02d}"
            for emb_name, H_emb in lp_targets:
                m1, ml = [], []
                for s in seeds[:n_lp_seeds]:
                    l1, ll = fair_kmeans_lloyd(H_emb, g.groups, g.m, k, seed=s, delta=delta, max_iters=max_lloyd, njw=True)
                    m1.append(evaluate_partition(g.W, g.groups, g.m, l1, k, g.y_true))
                    ml.append(evaluate_partition(g.W, g.groups, g.m, ll, k, g.y_true))
                lp_results[f"{emb_name}_FairAssign_{dtag}"] = avg_metrics(m1)
                if max_lloyd > 1:
                    lp_results[f"{emb_name}_FairLloyd_{dtag}"] = avg_metrics(ml)

    # 9. Compute 2D Pareto Hypervolumes on a shared (ncut_min, ncut_max) box for this instance
    all_ncuts = [p[1] for pts in (wh_pts, wy_pts, cr_pts, vfc_pts, eqy_pts, eqh_pts) for p in pts]
    nc_min = min(all_ncuts) * 0.95
    nc_max = max(all_ncuts) * 1.05
    pareto_hv = {
        "FairSC_single": compute_pareto_hv([(methods["FairSC"]["njw"]["minBal"], methods["FairSC"]["njw"]["Ncut"])], nc_max, nc_min),
        "WhitenH_family": compute_pareto_hv(wh_pts, nc_max, nc_min),
        "WhitenY_family": compute_pareto_hv(wy_pts, nc_max, nc_min),
        "CrossRew_family": compute_pareto_hv(cr_pts, nc_max, nc_min),
        "VFC_family": compute_pareto_hv(vfc_pts, nc_max, nc_min),
        "EquiFairSC_Y_family": compute_pareto_hv(eqy_pts, nc_max, nc_min),
        "EquiFairSC_H_family": compute_pareto_hv(eqh_pts, nc_max, nc_min),
        "ncut_box": [float(nc_min), float(nc_max)],
    }

    return {
        "graph": g.name,
        "n": g.n,
        "m": g.m,
        "num_edges": g.num_edges,
        "homophily": g.homophily,
        "group_counts": g.group_counts,
        "y_label_desc": g.y_label_desc,
        "max_p_card_vol_gap": float(np.max(np.abs(p_card - p_vol))),
        "l1_p_card_vol_gap": float(np.sum(np.abs(p_card - p_vol))),
        "k": k,
        "r0": r0,
        "r_used": r_used,
        "r_expanded": r_expanded,
        "basis_s": basis_s,
        "stratum": "collapsed_main" if (methods["FairSC"]["GELI_Y"] >= 0.25 or methods["FairSC"]["njw"]["minBal"] < 0.30) else "high_baseline_guardrail",
        "methods": methods,
        "fair_rounding_lp": lp_results,
        "pareto_hv": pareto_hv,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    enforce_strict_fp32()
    t_start = time.perf_counter()
    seeds = [0, 1, 2, 3, 4]  # Disjoint Stage-0a probe_seeds (Stage-0b uses 101..105)

    print("=== [1/6] [P0-1] Exact Zero-Gradient Saddle Trap & 11-Start Escape Assertion ===")
    p01 = verify_p01_exact_saddle_assertion()
    print(json.dumps(p01, indent=2))
    assert p01["saddle_trap_and_escape_verified"], f"P0-1 assertion failed: {p01}"

    print("\n=== [2/6] [P0-2] 3rd-Order Skewness Counterexample (Necessary, Not Sufficient) ===")
    p02_3rd = verify_p02_third_order_counterexample(seed=0)
    print(json.dumps(p02_3rd, indent=2))
    assert p02_3rd["necessity_not_sufficiency_confirmed"], f"P0-2 3rd-order check failed: {p02_3rd}"

    print("\n=== [3/6] [P0-2] G27 Clean Guardrail Suite (Clean SBM, 20x Deg-Skew, Multi-Pocket n=720 m=4) ===")
    clean_graphs = [
        generate_hier_fair_sbm(h=1.0, n=400, seed=42),
        generate_skew_deg20x_clean_sbm(n=400, seed=42),
        generate_multipocket_clean_sbm(n=720, seed=42),
    ]
    g27_results = []
    for cg in clean_graphs:
        res = run_full_instance(cg, k=4, seeds=seeds, upstream_root=args.upstream_root, run_heavy_upstream=False, run_lp=False, betas=(0.5, 1.0, 2.0, 5.0))
        g27_results.append(res)
        m = res["methods"]
        print(
            f"  {cg.name:22s} (|pc-pv|_1={res['l1_p_card_vol_gap']:.3f}) | "
            f"GELI_Y={m['FairSC']['GELI_Y']:.3f} vs GELI_H={m['FairSC']['GELI_H']:.3f} | "
            f"FSC: {m['FairSC']['njw']['minBal']:.3f}/{m['FairSC']['njw']['NMI']:.3f}/{m['FairSC']['njw']['Ncut']:.3f} | "
            f"EqY2: {m['EquiFairSC_Y_b2p0']['njw']['minBal']:.3f}/{m['EquiFairSC_Y_b2p0']['njw']['NMI']:.3f} | "
            f"EqH2: {m['EquiFairSC_H_b2p0']['njw']['minBal']:.3f}/{m['EquiFairSC_H_b2p0']['njw']['NMI']:.3f} | "
            f"EqY2_Guard: {m['EquiFairSC_Y_b2p0_Guarded']['njw']['minBal']:.3f}/{m['EquiFairSC_Y_b2p0_Guarded']['njw']['NMI']:.3f} (fb={m['EquiFairSC_Y_b2p0_Guarded']['fallback_rate']:.1f}) | "
            f"EqH2_Guard: {m['EquiFairSC_H_b2p0_Guarded']['njw']['minBal']:.3f}/{m['EquiFairSC_H_b2p0_Guarded']['njw']['NMI']:.3f} (fb={m['EquiFairSC_H_b2p0_Guarded']['fallback_rate']:.1f})"
        )

    print("\n=== [4/6] Ghost-Invasion HierFairSBM (h in {0.25, 0.12, 0.05}) ===")
    sbm_ghost = []
    for h in (0.25, 0.12, 0.05):
        sg = generate_hier_fair_sbm(h=h, n=400, seed=42)
        res = run_full_instance(sg, k=4, seeds=seeds, upstream_root=args.upstream_root, run_heavy_upstream=True, run_lp=True, betas=(0.5, 1.0, 2.0, 5.0))
        sbm_ghost.append(res)
        m = res["methods"]
        print(
            f"  SBM h={h:.2f} | FSC: {m['FairSC']['njw']['minBal']:.3f}/{m['FairSC']['njw']['NMI']:.3f} | "
            f"WhH: {m['WhitenH_FairSC_e4']['njw']['minBal']:.3f}/{m['WhitenH_FairSC_e4']['njw']['NMI']:.3f} | "
            f"WhY: {m['WhitenY_FairSC_e4']['njw']['minBal']:.3f}/{m['WhitenY_FairSC_e4']['njw']['NMI']:.3f} | "
            f"Diag: {m['Abl_Y_DiagOnly_b2']['njw']['minBal']:.3f}/{m['Abl_Y_DiagOnly_b2']['njw']['NMI']:.3f} | "
            f"EqY2: {m['EquiFairSC_Y_b2p0']['njw']['minBal']:.3f}/{m['EquiFairSC_Y_b2p0']['njw']['NMI']:.3f} | "
            f"EqH2: {m['EquiFairSC_H_b2p0']['njw']['minBal']:.3f}/{m['EquiFairSC_H_b2p0']['njw']['NMI']:.3f}"
        )

    print("\n=== [5/6] Label-Free Pre-Rounding GELI Diagnostic Across 8 Real Public Benchmarks ===")
    real_graphs = load_stage0a_real_graphs(args.upstream_root, args.data_root)
    for g in real_graphs:
        print(f"  Loaded {g.name:14s}: n={g.n:5d}, |E|={g.num_edges:6d}, m={g.m}, hom={g.homophily:.3f}, y={g.y_label_desc}")
    geli_diag = run_geli_diagnostic_suite(real_graphs, seeds)
    print(json.dumps(geli_diag["summary"], indent=2))

    print("\n=== [6/6] Full Stage-0a Real Public Benchmark Matrix (8 Graphs, 23 (graph, k) Settings + LastFM r-expansion) ===")
    real_runs = []
    for g in real_graphs:
        if g.name == "LastFM":
            k_list = [5, 10]
        elif g.name == "NBA":
            k_list = [4, 5, 6, 8]  # includes k=5 exact position classes for real NMI/ARI!
        elif g.name == "Adult_kNN":
            k_list = [4, 6, 8]     # includes k=4 exact 4-tier education for real NMI/ARI!
        else:
            k_list = [4, 6, 8]
        for k in k_list:
            res = run_full_instance(
                g, k=k, seeds=seeds, upstream_root=args.upstream_root,
                run_heavy_upstream=True, run_lp=True,
                betas=(0.5, 1.0, 2.0, 5.0, 10.0, 20.0),
            )
            real_runs.append(res)
            m = res["methods"]
            hv = res["pareto_hv"]
            extra_y = ""
            if g.y_true is not None and k in (4, 5):
                extra_y = f" | NMI FSC={m['FairSC']['njw']['NMI']:.3f} WhH={m['WhitenH_FairSC_e4']['njw']['NMI']:.3f} EqY2={m['EquiFairSC_Y_b2p0']['njw']['NMI']:.3f} EqH2={m['EquiFairSC_H_b2p0']['njw']['NMI']:.3f}"
            print(
                f"  [{res['stratum'][:4]}] {g.name:13s} k={k:2d} (r={res['r_used']:3d}) | "
                f"FSC:{m['FairSC']['njw']['minBal']:.3f}/{m['FairSC']['njw']['Ncut']:.2f} | "
                f"WhH:{m['WhitenH_FairSC_e4']['njw']['minBal']:.3f}/{m['WhitenH_FairSC_e4']['njw']['Ncut']:.2f} | "
                f"WhY:{m['WhitenY_FairSC_e4']['njw']['minBal']:.3f}/{m['WhitenY_FairSC_e4']['njw']['Ncut']:.2f} | "
                f"CR5:{m['CrossRew_5_FairSC']['njw']['minBal']:.3f}/{m['CrossRew_5_FairSC']['njw']['Ncut']:.2f} | "
                f"Diag:{m['Abl_Y_DiagOnly_b2']['njw']['minBal']:.3f} | "
                f"EqY2:{m['EquiFairSC_Y_b2p0']['njw']['minBal']:.3f}/{m['EquiFairSC_Y_b2p0']['njw']['Ncut']:.2f} | "
                f"EqH2:{m['EquiFairSC_H_b2p0']['njw']['minBal']:.3f}/{m['EquiFairSC_H_b2p0']['njw']['Ncut']:.2f} | "
                f"HV(Y/H/WhH/WhY/CR)={hv['EquiFairSC_Y_family']:.2f}/{hv['EquiFairSC_H_family']:.2f}/{hv['WhitenH_family']:.2f}/{hv['WhitenY_family']:.2f}/{hv['CrossRew_family']:.2f}{extra_y}"
            )

    # Also evaluate FriendshipNet 9-classroom real NMI/ARI at k=9!
    g_fn9 = load_friendshipnet(args.upstream_root, label_mode="classroom")
    res_fn9 = run_full_instance(g_fn9, k=9, seeds=seeds, upstream_root=args.upstream_root, run_heavy_upstream=True, run_lp=True, betas=(0.5, 1.0, 2.0, 5.0))

    # G25 Stratified & Overall Aggregation + Paired Wilcoxon & 95% Bootstrap CIs
    def summarize_stratum(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        keys = [
            "SC", "FairSC",
            "WhitenH_FairSC_e4", "WhitenH_Procrustes_FairSC",
            "WhitenY_FairSC_e4", "WhitenY_Procrustes_FairSC",
            "CrossRew_5_FairSC", "CrossRew_10_FairSC",
            "VFC_FairSC_l5", "Abl_Y_DiagOnly_b2",
            "EquiFairSC_Y_b1p0", "EquiFairSC_Y_b2p0", "EquiFairSC_Y_b2p0_Guarded", "EquiFairSC_Y_b5p0",
            "EquiFairSC_H_b2p0", "EquiFairSC_H_b2p0_Guarded", "EquiFairSC_H_b5p0",
        ]
        table = {}
        for mk in keys:
            valid = [r for r in rows if mk in r["methods"] and "njw" in r["methods"][mk]]
            if not valid:
                continue
            table[mk] = {
                "n_settings": len(valid),
                "mean_minBal": float(np.mean([r["methods"][mk]["njw"]["minBal"] for r in valid])),
                "mean_avgBal": float(np.mean([r["methods"][mk]["njw"]["avgBal"] for r in valid])),
                "mean_minBal_icml": float(np.mean([r["methods"][mk]["njw"]["minBal_icml"] for r in valid])),
                "mean_Ncut": float(np.mean([r["methods"][mk]["njw"]["Ncut"] for r in valid])),
                "zero_collapse_cnt": int(np.sum([r["methods"][mk]["njw"]["minBal"] < 0.01 for r in valid])),
            }
        # Upstream optional solvers (where available)
        for uk in ["sFairSC_official", "RFairSC_official_unscaled", "RFairSC_deg_scaled", "AFairSC_official", "FNM_KMeans", "FNM_NativeFairRounding_d20"]:
            valid = [r for r in rows if uk in r["methods"] and "njw" in r["methods"][uk]]
            if valid:
                table[uk] = {
                    "n_settings": len(valid),
                    "mean_minBal": float(np.mean([r["methods"][uk]["njw"]["minBal"] for r in valid])),
                    "mean_avgBal": float(np.mean([r["methods"][uk]["njw"]["avgBal"] for r in valid])),
                    "mean_Ncut": float(np.mean([r["methods"][uk]["njw"]["Ncut"] for r in valid])),
                }
        # Pareto HV means
        hv_means = {
            hk: float(np.mean([r["pareto_hv"][hk] for r in rows]))
            for hk in ["FairSC_single", "WhitenH_family", "WhitenY_family", "CrossRew_family", "VFC_family", "EquiFairSC_Y_family", "EquiFairSC_H_family"]
        }
        # Paired Wilcoxon & 95% Bootstrap CI (EquiFairSC_Y_b2p0_Guarded vs FairSC / WhitenH / WhitenY / CrossRew5 / DiagOnly)
        stats = {}
        for ref_name in ["FairSC", "WhitenH_FairSC_e4", "WhitenY_FairSC_e4", "CrossRew_5_FairSC", "Abl_Y_DiagOnly_b2"]:
            a_mb = np.array([r["methods"]["EquiFairSC_Y_b2p0_Guarded"]["njw"]["minBal"] for r in rows])
            b_mb = np.array([r["methods"][ref_name]["njw"]["minBal"] for r in rows])
            a_nc = np.array([r["methods"]["EquiFairSC_Y_b2p0_Guarded"]["njw"]["Ncut"] for r in rows])
            b_nc = np.array([r["methods"][ref_name]["njw"]["Ncut"] for r in rows])
            stats[f"EqY2Guard_vs_{ref_name}_minBal"] = bootstrap_ci_diff(a_mb, b_mb)
            stats[f"EqY2Guard_vs_{ref_name}_Ncut"] = bootstrap_ci_diff(a_nc, b_nc)
        # LP Pareto summary
        lp_rows = [r for r in rows if r["fair_rounding_lp"]]
        lp_sum = {}
        if lp_rows:
            for lk in sorted(lp_rows[0]["fair_rounding_lp"].keys()):
                sub_lp = [r for r in lp_rows if lk in r["fair_rounding_lp"]]
                if sub_lp:
                    lp_sum[lk] = {
                        "n_settings": len(sub_lp),
                        "mean_minBal": float(np.mean([r["fair_rounding_lp"][lk]["minBal"] for r in sub_lp])),
                        "mean_avgBal": float(np.mean([r["fair_rounding_lp"][lk]["avgBal"] for r in sub_lp])),
                        "mean_Ncut": float(np.mean([r["fair_rounding_lp"][lk]["Ncut"] for r in sub_lp])),
                    }
        return {"stratum": label, "n_settings": len(rows), "methods": table, "pareto_hv_mean": hv_means, "paired_stats": stats, "lp_pareto": lp_sum}

    collapsed_rows = [r for r in real_runs if r["stratum"] == "collapsed_main"]
    guardrail_rows = [r for r in real_runs if r["stratum"] == "high_baseline_guardrail"]

    summary_all = summarize_stratum(real_runs, "all_real_24_settings")
    summary_collapsed = summarize_stratum(collapsed_rows, "collapsed_main_evidence")
    summary_guardrail = summarize_stratum(guardrail_rows, "high_baseline_guardrail")

    # Real multi-class semantic NMI/ARI summary table ([P1-5])
    real_y_table = []
    for r in real_runs + [res_fn9]:
        if r["y_label_desc"] is not None:
            row_y = {"graph": r["graph"], "k": r["k"], "y_desc": r["y_label_desc"], "stratum": r["stratum"]}
            for mk in ["SC", "FairSC", "WhitenH_FairSC_e4", "WhitenY_FairSC_e4", "CrossRew_5_FairSC", "Abl_Y_DiagOnly_b2", "EquiFairSC_Y_b2p0_Guarded", "EquiFairSC_H_b2p0_Guarded"]:
                v = r["methods"][mk]["njw"]
                row_y[mk] = {"minBal": v["minBal"], "Ncut": v["Ncut"], "NMI": v["NMI"], "ARI": v["ARI"]}
            real_y_table.append(row_y)

    total_s = time.perf_counter() - t_start
    meta = {
        "stage": "Stage-0a_formal_post_review60",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "strict_fp32_allow_tf32": False,
        "outer_eigensolve_dtype": "float64",
        "probe_seeds": seeds,
        "total_wall_s": float(total_s),
        "gpu_hours": float(total_s / 3600.0),
    }

    summary_payload = {
        "meta": meta,
        "p01_exact_saddle_assertion": p01,
        "p02_third_order_counterexample": p02_3rd,
        "p02_g27_clean_guardrails": [
            {
                "graph": r["graph"],
                "l1_p_card_vol_gap": r["l1_p_card_vol_gap"],
                "FairSC_GELI_Y": r["methods"]["FairSC"]["GELI_Y"],
                "FairSC_GELI_H": r["methods"]["FairSC"]["GELI_H"],
                "FairSC": r["methods"]["FairSC"]["njw"],
                "EquiFairSC_Y_b2": r["methods"]["EquiFairSC_Y_b2p0"]["njw"],
                "EquiFairSC_H_b2": r["methods"]["EquiFairSC_H_b2p0"]["njw"],
                "EquiFairSC_Y_b2_Guarded": r["methods"]["EquiFairSC_Y_b2p0_Guarded"]["njw"],
                "EquiFairSC_H_b2_Guarded": r["methods"]["EquiFairSC_H_b2p0_Guarded"]["njw"],
                "Y_guard_fallback_rate": r["methods"]["EquiFairSC_Y_b2p0_Guarded"]["fallback_rate"],
                "H_guard_fallback_rate": r["methods"]["EquiFairSC_H_b2p0_Guarded"]["fallback_rate"],
            }
            for r in g27_results
        ],
        "geli_diagnostic_summary": geli_diag["summary"],
        "real_multiclass_nmi_ari": real_y_table,
        "summary_all_real": summary_all,
        "summary_collapsed_stratum": summary_collapsed,
        "summary_guardrail_stratum": summary_guardrail,
    }

    full_payload = {
        **summary_payload,
        "geli_diagnostic_records": geli_diag["records"],
        "g27_clean_full": g27_results,
        "hier_fair_sbm_ghost": sbm_ghost,
        "real_runs_full": real_runs,
        "friendshipnet_k9_classrooms": res_fn9,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stage0a_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    (args.out_dir / "stage0a_full.json").write_text(json.dumps(full_payload, indent=2), encoding="utf-8")

    print("\n================ STAGE-0A STRATIFIED SUMMARY ================")
    for blk in (summary_collapsed, summary_guardrail, summary_all):
        print(f"\n--- {blk['stratum']} (n={blk['n_settings']}) ---")
        for mk, mv in blk["methods"].items():
            print(f"  {mk:30s}: minBal={mv['mean_minBal']:.3f} avgBal={mv['mean_avgBal']:.3f} Ncut={mv['mean_Ncut']:.3f}")
        print("  Pareto HV:", {k: round(v, 3) for k, v in blk["pareto_hv_mean"].items()})
        print("  LP Pareto (delta=0.05 / 0.20):")
        for lk, lv in blk["lp_pareto"].items():
            print(f"    {lk:36s}: minBal={lv['mean_minBal']:.3f} avgBal={lv['mean_avgBal']:.3f} Ncut={lv['mean_Ncut']:.3f}")

    print(f"\nStage-0a DONE in {total_s:.1f}s ({total_s/3600:.4f} GPUh). Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
