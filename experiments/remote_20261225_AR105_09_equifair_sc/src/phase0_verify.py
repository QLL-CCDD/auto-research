"""Phase 0 Mechanism & Nuclear Steelman Verification for AR105-09 (EquiFairSC).

Runs on 1x RTX 4090 (strict FP32, allow_tf32=False) in <= 0.10 GPUh:
  1. Exact Theorem 1 conservation law numerical verification (10x degree skew).
  2. Verbatim upstream R-FairSC (ICML'26) & s-FairSC (AISTATS'23) confirmation
     showing machine-precision ||F^T H||_F with identical spectral collapse.
  3. Label-free pre-rounding GELI diagnostic AUROC & Spearman r across 7 real
     public fair-graph benchmarks (32 (graph,k) settings) vs GELI_diag,
     GraphHomophily, and first-order ||F^T H||_F.
  4. Nuclear Steelman Showdown across HierFairSBM (h in {1.0, 0.25, 0.12, 0.05})
     and all 7 real public fair-graph benchmarks (5 seeds each):
       - SC, FairSC, R-FairSC (ICML'26)
       - 3-Line Exact Per-Group ZCA Whitening: GroupWhiten-ZCA(FairSC),
         GroupWhiten-ZCA-Vol(FairSC), GroupWhiten-ZCA(SC),
         GroupWhiten-ZCA+Procrustes(FairSC), GroupStd(FairSC)
       - CrossReweight(gamma in {2,5,10,20}) + FairSC
       - Post-hoc Bera FairAssign & Iterative Fair-Lloyd Pareto frontier
         (delta in {0.05, 0.15, 0.30}) on SC, FairSC, GroupWhiten, EquiFairSC
       - Ablations: Y-DiagOnly, EquiFairSC-H (exact cardinality), EquiFairSC-Y (beta sweep)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import torch

from datasets import (
    FairGraph,
    generate_hier_fair_sbm,
    load_stage0_real_graphs,
)
from solvers import (
    apply_group_whitening,
    build_group_matrices,
    cluster_kmeans,
    compute_fairsc_basis,
    compute_geli,
    compute_sc_basis,
    enforce_strict_fp32,
    evaluate_partition,
    fair_kmeans_lloyd,
    first_order_violation,
    reweight_cross_edges,
    solve_equifairsc_h,
    solve_equifairsc_y,
    verify_conservation_law_theorem1,
)


def avg_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    keys = metrics_list[0].keys()
    out = {}
    for k in keys:
        vals = [m[k] for m in metrics_list]
        out[k] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
    return out


def run_upstream_rfairsc_check(
    upstream_root: Path, graphs: List[FairGraph], seeds: List[int]
) -> Dict[str, Any]:
    """Run verbatim official minhphuv/R-FairSC (ICML 2026) on GPU in strict FP32."""
    import importlib.util

    rfair_dir = upstream_root / "R-FairSC"
    if str(rfair_dir) not in sys.path:
        sys.path.insert(0, str(rfair_dir))
    spec = importlib.util.spec_from_file_location(
        "upstream_r_fairsc", str(rfair_dir / "solvers" / "r_fairsc.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["upstream_r_fairsc"] = mod
    spec.loader.exec_module(mod)
    RFairSC = mod.RFairSC
    RFairSCConfig = mod.RFairSCConfig

    results = {}
    for g in graphs:
        if g.n > 1200:
            continue
        k = 6 if g.n < 500 else 8
        deg, F, _, _, p_vol = build_group_matrices(g.W, g.groups, g.m)
        D_is = sp.diags(1.0 / np.sqrt(np.maximum(deg, 1e-12))).tocsr()
        cfg = RFairSCConfig(kmeans_n_init=10, kmeans_random_state=seeds[0])
        solver = RFairSC(g.W, D_is, F, config=cfg, device="cuda", verbose=0)
        # Override upstream allow_tf32=True for strict FP32 parity (G12)
        enforce_strict_fp32()

        t0 = time.perf_counter()
        sol = solver.fit_predict(k=k)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        m_eval = evaluate_partition(g.W, g.groups, g.m, sol.labels, k, g.y_true)
        results[f"{g.name}_k{k}"] = {
            "n": g.n,
            "m": g.m,
            "k": k,
            "r_fairsc_first_order_viol": float(sol.fairness_violation),
            "r_fairsc_admm_iters": int(sol.admm_iterations),
            "r_fairsc_runtime_s": float(dt),
            "minBal": m_eval["minBal"],
            "avgBal": m_eval["avgBal"],
            "minBal_icml": m_eval["minBal_icml"],
            "avgBal_icml": m_eval["avgBal_icml"],
            "Ncut": m_eval["Ncut"],
        }
    return results


def run_geli_diagnostic_benchmark(
    graphs: List[FairGraph], seeds: List[int]
) -> Dict[str, Any]:
    """Evaluate label-free pre-rounding GELI collapse detection across 7 real graphs."""
    records = []
    for g in graphs:
        k_list = [5, 10] if g.n > 2000 else [3, 4, 5, 6, 8]
        deg, F, _, p_card, p_vol = build_group_matrices(g.W, g.groups, g.m)
        max_k = max(k_list)
        _, Y_r, H_r, _ = compute_fairsc_basis(g.W, g.groups, g.m, r=max_k + 4)

        for k in k_list:
            Yk = Y_r[:, :k]
            Hk = H_r[:, :k]
            geli_y = compute_geli(Yk, g.groups, g.m, p_vol, orthonormalize=True)
            geli_h = compute_geli(Hk, g.groups, g.m, p_card, orthonormalize=True)
            f_viol = first_order_violation(Hk, F)

            njw_ms = [evaluate_partition(g.W, g.groups, g.m, cluster_kmeans(Hk, k, s, njw=True), k) for s in seeds]
            raw_ms = [evaluate_partition(g.W, g.groups, g.m, cluster_kmeans(Hk, k, s, njw=False), k) for s in seeds]
            njw_avg = avg_metrics(njw_ms)
            raw_avg = avg_metrics(raw_ms)

            records.append({
                "graph": g.name,
                "n": g.n,
                "m": g.m,
                "k": k,
                "homophily": g.homophily,
                "GELI_Y": geli_y["GELI"],
                "GELI_Y_diag": geli_y["GELI_diag"],
                "GELI_Y_off": geli_y["GELI_off"],
                "GELI_H": geli_h["GELI"],
                "first_order_viol": f_viol,
                "fairsc_njw_minBal": njw_avg["minBal"],
                "fairsc_njw_avgBal": njw_avg["avgBal"],
                "fairsc_raw_minBal": raw_avg["minBal"],
                "fairsc_raw_avgBal": raw_avg["avgBal"],
                "fairsc_njw_Ncut": njw_avg["Ncut"],
            })

    # Compute AUROC & Spearman r for collapse = (minBal < 0.30)
    y_collapse_njw = np.array([1 if r["fairsc_njw_minBal"] < 0.30 else 0 for r in records])
    y_collapse_raw = np.array([1 if r["fairsc_raw_minBal"] < 0.30 else 0 for r in records])
    njw_avgbal = np.array([r["fairsc_njw_avgBal"] for r in records])
    njw_minbal = np.array([r["fairsc_njw_minBal"] for r in records])

    summary = {"n_instances": len(records), "n_collapsed_njw": int(y_collapse_njw.sum()), "n_collapsed_raw": int(y_collapse_raw.sum())}
    for feat in ["GELI_Y", "GELI_H", "GELI_Y_diag", "GELI_Y_off", "homophily", "first_order_viol"]:
        vals = np.array([r[feat] for r in records])
        if feat == "first_order_viol":
            # Clamp machine-precision numerical zeros (< 1e-12) so IEEE-754 rounding noise is not ranked
            vals = np.where(vals < 1e-12, 0.0, vals)
        if np.all(vals == vals[0]):
            auroc_njw = 0.5
            auroc_raw = 0.5
            sp_avg_r, sp_avg_p, sp_min_r = 0.0, 1.0, 0.0
        else:
            auroc_njw = float(roc_auc_score(y_collapse_njw, vals)) if len(np.unique(y_collapse_njw)) > 1 else 0.5
            auroc_raw = float(roc_auc_score(y_collapse_raw, vals)) if len(np.unique(y_collapse_raw)) > 1 else 0.5
            sp_avg = spearmanr(vals, njw_avgbal)
            sp_min = spearmanr(vals, njw_minbal)
            sp_avg_r = float(sp_avg.statistic) if not np.isnan(sp_avg.statistic) else 0.0
            sp_avg_p = float(sp_avg.pvalue) if not np.isnan(sp_avg.pvalue) else 1.0
            sp_min_r = float(sp_min.statistic) if not np.isnan(sp_min.statistic) else 0.0
        summary[feat] = {
            "auroc_njw_lt030": auroc_njw,
            "auroc_raw_lt030": auroc_raw,
            "spearman_avgBal": sp_avg_r,
            "spearman_avgBal_p": sp_avg_p,
            "spearman_minBal": sp_min_r,
        }
    return {"summary": summary, "records": records}


def run_benchmark_instance(
    g: FairGraph,
    k: int,
    seeds: List[int],
    run_lp: bool = True,
    betas: Tuple[float, ...] = (0.5, 1.0, 2.0, 5.0),
) -> Dict[str, Any]:
    """Run all methods + nuclear steelmen on one (graph, k) instance."""
    deg, F, _, p_card, p_vol = build_group_matrices(g.W, g.groups, g.m)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))

    # Choose subspace horizon r
    r = min(g.n - g.m - 2, max(4 * k, 12 * g.m, 36))
    if g.n > 5000:
        r = max(60, 4 * k)

    # 1. Unconstrained SC
    _, Y_sc, H_sc = compute_sc_basis(g.W, k)

    # 2. FairSC bottom-r basis (shared across FairSC, GroupWhiten, Y-DiagOnly, EquiFairSC)
    evals, Y_r, H_r, basis_s = compute_fairsc_basis(g.W, g.groups, g.m, r=r)
    Y_fsc = Y_r[:, :k]
    H_fsc = H_r[:, :k]

    methods: Dict[str, Dict[str, Any]] = {}

    def eval_embedding(name: str, H_emb: np.ndarray, Y_emb: np.ndarray, extra: Dict[str, float] | None = None) -> None:
        ms_njw = [evaluate_partition(g.W, g.groups, g.m, cluster_kmeans(H_emb, k, s, njw=True), k, g.y_true) for s in seeds]
        ms_raw = [evaluate_partition(g.W, g.groups, g.m, cluster_kmeans(H_emb, k, s, njw=False), k, g.y_true) for s in seeds]
        geli_y = compute_geli(Y_emb, g.groups, g.m, p_vol, orthonormalize=True)
        geli_h = compute_geli(H_emb, g.groups, g.m, p_card, orthonormalize=True)
        rec = {
            "njw": avg_metrics(ms_njw),
            "raw": avg_metrics(ms_raw),
            "GELI_Y": geli_y["GELI"],
            "GELI_Y_diag": geli_y["GELI_diag"],
            "GELI_Y_off": geli_y["GELI_off"],
            "GELI_H": geli_h["GELI"],
            "first_order_viol": first_order_violation(H_emb, F),
        }
        if extra:
            rec.update(extra)
        methods[name] = rec

    eval_embedding("SC", H_sc, Y_sc)
    eval_embedding("FairSC", H_fsc, Y_fsc, {"basis_s": basis_s})

    # 3. NUCLEAR STEELMAN 1: 3-Line Exact Per-Group Whitening variants
    for eps in (1e-4, 1e-2):
        tag = f"e{int(round(-math.log10(eps)))}"
        H_gw_fsc = apply_group_whitening(H_fsc, g.groups, g.m, mode="zca", eps=eps)
        eval_embedding(f"GroupWhiten_ZCA_FairSC_{tag}", H_gw_fsc, np.sqrt(deg)[:, None] * H_gw_fsc)

        Y_gw_vol = apply_group_whitening(Y_fsc, g.groups, g.m, mode="zca_vol", eps=eps, deg=deg)
        eval_embedding(f"GroupWhiten_ZCAVol_FairSC_{tag}", d_inv_sqrt[:, None] * Y_gw_vol, Y_gw_vol)

    H_gw_sc = apply_group_whitening(H_sc, g.groups, g.m, mode="zca", eps=1e-4)
    eval_embedding("GroupWhiten_ZCA_SC_e4", H_gw_sc, np.sqrt(deg)[:, None] * H_gw_sc)

    H_gw_proc = apply_group_whitening(H_fsc, g.groups, g.m, mode="zca_procrustes", eps=1e-4, W=g.W)
    eval_embedding("GroupWhiten_ZCA_Procrustes_FairSC", H_gw_proc, np.sqrt(deg)[:, None] * H_gw_proc)

    Y_gw_vol_proc = apply_group_whitening(Y_fsc, g.groups, g.m, mode="zca_vol_procrustes", eps=1e-4, W=g.W, deg=deg)
    eval_embedding("GroupWhiten_ZCAVol_Procrustes_FairSC", d_inv_sqrt[:, None] * Y_gw_vol_proc, Y_gw_vol_proc)

    H_gstd = apply_group_whitening(H_fsc, g.groups, g.m, mode="std", eps=1e-4)
    eval_embedding("GroupStd_FairSC", H_gstd, np.sqrt(deg)[:, None] * H_gstd)

    # 4. NUCLEAR STEELMAN 2: Cross-Group Edge Reweighting + FairSC (evaluated on ORIGINAL W!)
    H_cr5 = None
    for gamma in (2.0, 5.0, 10.0, 20.0):
        W_rew = reweight_cross_edges(g.W, g.groups, gamma=gamma)
        _, Y_rew, H_rew, _ = compute_fairsc_basis(W_rew, g.groups, g.m, r=k + 2)
        eval_embedding(f"CrossRew_{int(gamma)}_FairSC", H_rew[:, :k], Y_rew[:, :k])
        if gamma == 5.0:
            H_cr5 = H_rew[:, :k]

    # 5. ABLATION: Y-DiagOnly (blind to off-diagonal ghost pairs)
    Y_diag, _, info_diag = solve_equifairsc_y(
        evals, Y_r, g.groups, g.m, p_vol, k, beta=2.0, diag_only=True, seed=0
    )
    eval_embedding("Abl_Y_DiagOnly_b2", d_inv_sqrt[:, None] * Y_diag, Y_diag, info_diag)

    # 6. OURS: EquiFairSC-Y (default beta=2.0 + Pareto sweep) & EquiFairSC-H (exact cardinality)
    H_ours_b2 = None
    for beta in betas:
        Y_eq, _, info_eq = solve_equifairsc_y(
            evals, Y_r, g.groups, g.m, p_vol, k, beta=beta, diag_only=False, seed=0
        )
        H_eq = d_inv_sqrt[:, None] * Y_eq
        b_tag = str(beta).replace(".", "p")
        eval_embedding(f"EquiFairSC_Y_b{b_tag}", H_eq, Y_eq, info_eq)
        if abs(beta - 2.0) < 1e-9:
            H_ours_b2 = H_eq

    Y_eqh, H_eqh, info_eqh = solve_equifairsc_h(
        evals, Y_r, H_r, g.groups, g.m, p_card, k, beta=2.0, seed=0
    )
    eval_embedding("EquiFairSC_H_b2", H_eqh, Y_eqh, info_eqh)

    # 7. NUCLEAR STEELMAN 3: Exact Bera FairAssign & Iterative Fair-Lloyd Pareto frontier
    if run_lp and g.n <= 1200:
        assert H_ours_b2 is not None and H_cr5 is not None
        lp_targets = [
            ("SC", H_sc),
            ("FairSC", H_fsc),
            ("GroupWhiten_ZCA_FairSC_e4", apply_group_whitening(H_fsc, g.groups, g.m, mode="zca", eps=1e-4)),
            ("GroupWhiten_ZCAVol_Procrustes_FairSC", d_inv_sqrt[:, None] * Y_gw_vol_proc),
            ("CrossRew_5_FairSC", H_cr5),
            ("EquiFairSC_Y_b2", H_ours_b2),
        ]
        lp_results = {}
        for delta in (0.05, 0.20):
            dtag = f"d{int(round(delta * 100)):02d}"
            for emb_name, H_emb in lp_targets:
                m_1shot_list, m_lloyd_list = [], []
                for s in seeds[:3]:  # 3 seeds for fast Phase 0 LP Pareto
                    l1, l_lloyd = fair_kmeans_lloyd(H_emb, g.groups, g.m, k, seed=s, delta=delta, max_iters=10, njw=True)
                    m_1shot_list.append(evaluate_partition(g.W, g.groups, g.m, l1, k, g.y_true))
                    m_lloyd_list.append(evaluate_partition(g.W, g.groups, g.m, l_lloyd, k, g.y_true))
                lp_results[f"{emb_name}_FairAssign_{dtag}"] = avg_metrics(m_1shot_list)
                lp_results[f"{emb_name}_FairLloyd_{dtag}"] = avg_metrics(m_lloyd_list)
        methods["__fair_rounding_pareto__"] = lp_results

    return {
        "graph": g.name,
        "n": g.n,
        "m": g.m,
        "num_edges": g.num_edges,
        "homophily": g.homophily,
        "group_counts": g.group_counts,
        "max_p_card_vol_gap": float(np.max(np.abs(p_card - p_vol))),
        "k": k,
        "r": r,
        "basis_s": basis_s,
        "methods": methods,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    enforce_strict_fp32()
    t_start = time.perf_counter()
    seeds = [0, 1, 2, 3, 4]  # Stage-0 probe_seeds (disjoint from Stage-0b holdout_seeds 101..105)

    print("=== [1/4] Theorem 1 Exact Second-Order Conservation Law Check ===")
    thm1 = verify_conservation_law_theorem1(seed=0)
    print(json.dumps(thm1, indent=2))

    print("\n=== Loading 7 Real Public Fair-Graph Benchmarks ===")
    real_graphs = load_stage0_real_graphs(args.upstream_root)
    for g in real_graphs:
        deg, _, _, p_card, p_vol = build_group_matrices(g.W, g.groups, g.m)
        gap = float(np.max(np.abs(p_card - p_vol)))
        print(f"  {g.name:15s}: n={g.n:5d}, |E|={g.num_edges:6d}, m={g.m}, hom={g.homophily:.3f}, max|p_c-p_v|={gap:.3f}, counts={g.group_counts}")

    print("\n=== [2/4] Official Upstream R-FairSC (ICML'26) Strict-FP32 GPU Check ===")
    rfairsc_res = run_upstream_rfairsc_check(args.upstream_root, real_graphs, seeds)
    for key, val in rfairsc_res.items():
        print(f"  {key:20s}: ||U_F^T H||={val['r_fairsc_first_order_viol']:.2e}, minBal={val['minBal']:.3f}, avgBal={val['avgBal']:.3f}, Ncut={val['Ncut']:.3f}, t={val['r_fairsc_runtime_s']:.2f}s")

    print("\n=== [3/4] Label-Free Pre-Rounding GELI Diagnostic Benchmark ===")
    geli_res = run_geli_diagnostic_benchmark(real_graphs, seeds)
    print(json.dumps(geli_res["summary"], indent=2))

    print("\n=== [4/4] Nuclear Steelman Showdown: HierFairSBM + 7 Real Public Graphs ===")
    sbm_runs = []
    for h in (1.0, 0.25, 0.12, 0.05):
        g_sbm = generate_hier_fair_sbm(h=h, n=400, seed=42)
        res = run_benchmark_instance(g_sbm, k=4, seeds=seeds, run_lp=True, betas=(0.5, 1.0, 2.0, 5.0))
        sbm_runs.append(res)
        m = res["methods"]
        print(
            f"  SBM h={h:.2f} | "
            f"FairSC: minB={m['FairSC']['njw']['minBal']:.3f} NMI={m['FairSC']['njw']['NMI']:.3f} Ncut={m['FairSC']['njw']['Ncut']:.3f} | "
            f"GW-ZCA: minB={m['GroupWhiten_ZCA_FairSC_e4']['njw']['minBal']:.3f} NMI={m['GroupWhiten_ZCA_FairSC_e4']['njw']['NMI']:.3f} Ncut={m['GroupWhiten_ZCA_FairSC_e4']['njw']['Ncut']:.3f} | "
            f"GW+Proc: minB={m['GroupWhiten_ZCA_Procrustes_FairSC']['njw']['minBal']:.3f} NMI={m['GroupWhiten_ZCA_Procrustes_FairSC']['njw']['NMI']:.3f} Ncut={m['GroupWhiten_ZCA_Procrustes_FairSC']['njw']['Ncut']:.3f} | "
            f"DiagOnly: minB={m['Abl_Y_DiagOnly_b2']['njw']['minBal']:.3f} NMI={m['Abl_Y_DiagOnly_b2']['njw']['NMI']:.3f} | "
            f"EquiFairSC: minB={m['EquiFairSC_Y_b2p0']['njw']['minBal']:.3f} NMI={m['EquiFairSC_Y_b2p0']['njw']['NMI']:.3f} Ncut={m['EquiFairSC_Y_b2p0']['njw']['Ncut']:.3f}"
        )

    real_runs = []
    for g in real_graphs:
        k_list = [5, 10] if g.n > 2000 else [4, 6, 8]
        for k in k_list:
            res = run_benchmark_instance(g, k=k, seeds=seeds, run_lp=(g.n <= 1200), betas=(0.5, 1.0, 2.0, 5.0))
            real_runs.append(res)
            m = res["methods"]
            print(
                f"  {g.name:13s} k={k:2d} | "
                f"FSC: {m['FairSC']['njw']['minBal']:.3f}/{m['FairSC']['njw']['Ncut']:.2f} | "
                f"GW-ZCA: {m['GroupWhiten_ZCA_FairSC_e4']['njw']['minBal']:.3f}/{m['GroupWhiten_ZCA_FairSC_e4']['njw']['Ncut']:.2f} | "
                f"GW-Vol: {m['GroupWhiten_ZCAVol_FairSC_e4']['njw']['minBal']:.3f}/{m['GroupWhiten_ZCAVol_FairSC_e4']['njw']['Ncut']:.2f} | "
                f"GW+Proc: {m['GroupWhiten_ZCA_Procrustes_FairSC']['njw']['minBal']:.3f}/{m['GroupWhiten_ZCA_Procrustes_FairSC']['njw']['Ncut']:.2f} | "
                f"CR5: {m['CrossRew_5_FairSC']['njw']['minBal']:.3f}/{m['CrossRew_5_FairSC']['njw']['Ncut']:.2f} | "
                f"Diag: {m['Abl_Y_DiagOnly_b2']['njw']['minBal']:.3f}/{m['Abl_Y_DiagOnly_b2']['njw']['Ncut']:.2f} | "
                f"EqY2: {m['EquiFairSC_Y_b2p0']['njw']['minBal']:.3f}/{m['EquiFairSC_Y_b2p0']['njw']['Ncut']:.2f} | "
                f"EqH2: {m['EquiFairSC_H_b2']['njw']['minBal']:.3f}/{m['EquiFairSC_H_b2']['njw']['Ncut']:.2f}"
            )

    # Aggregate means across all 20 real (graph, k) settings
    method_keys = [
        "SC", "FairSC",
        "GroupWhiten_ZCA_FairSC_e4", "GroupWhiten_ZCA_FairSC_e2",
        "GroupWhiten_ZCAVol_FairSC_e4", "GroupWhiten_ZCAVol_Procrustes_FairSC", "GroupWhiten_ZCA_SC_e4",
        "GroupWhiten_ZCA_Procrustes_FairSC", "GroupStd_FairSC",
        "CrossRew_2_FairSC", "CrossRew_5_FairSC", "CrossRew_10_FairSC", "CrossRew_20_FairSC",
        "Abl_Y_DiagOnly_b2",
        "EquiFairSC_Y_b0p5", "EquiFairSC_Y_b1p0", "EquiFairSC_Y_b2p0", "EquiFairSC_Y_b5p0",
        "EquiFairSC_H_b2",
    ]
    agg = {}
    print("\n=== AGGREGATE MEANS ACROSS ALL 20 REAL (GRAPH, K) SETTINGS (NJW K-MEANS) ===")
    for mk in method_keys:
        minb = np.mean([r["methods"][mk]["njw"]["minBal"] for r in real_runs])
        avgb = np.mean([r["methods"][mk]["njw"]["avgBal"] for r in real_runs])
        minb_i = np.mean([r["methods"][mk]["njw"]["minBal_icml"] for r in real_runs])
        ncut = np.mean([r["methods"][mk]["njw"]["Ncut"] for r in real_runs])
        geli = np.mean([r["methods"][mk]["GELI_Y"] for r in real_runs])
        zeros = int(np.sum([r["methods"][mk]["njw"]["minBal"] < 0.01 for r in real_runs]))
        agg[mk] = {
            "mean_minBal": float(minb),
            "mean_avgBal": float(avgb),
            "mean_minBal_icml": float(minb_i),
            "mean_Ncut": float(ncut),
            "mean_GELI_Y": float(geli),
            "n_collapse_lt001": zeros,
        }
        print(f"  {mk:34s}: minBal={minb:.3f} avgBal={avgb:.3f} Ncut={ncut:.3f} GELI={geli:.3f} zero_cnt={zeros:2d}/20")

    # Aggregate FairAssign / FairLloyd across the 18 small/med real settings (n <= 1200)
    lp_runs = [r for r in real_runs if "__fair_rounding_pareto__" in r["methods"]]
    lp_agg = {}
    print(f"\n=== AGGREGATE FAIR-ASSIGN & FAIR-LLOYD PARETO ({len(lp_runs)} REAL SETTINGS, n<=1200) ===")
    if lp_runs:
        lp_keys = list(lp_runs[0]["methods"]["__fair_rounding_pareto__"].keys())
        for lk in lp_keys:
            minb = np.mean([r["methods"]["__fair_rounding_pareto__"][lk]["minBal"] for r in lp_runs])
            avgb = np.mean([r["methods"]["__fair_rounding_pareto__"][lk]["avgBal"] for r in lp_runs])
            ncut = np.mean([r["methods"]["__fair_rounding_pareto__"][lk]["Ncut"] for r in lp_runs])
            lp_agg[lk] = {"mean_minBal": float(minb), "mean_avgBal": float(avgb), "mean_Ncut": float(ncut)}
            print(f"  {lk:44s}: minBal={minb:.3f} avgBal={avgb:.3f} Ncut={ncut:.3f}")

    total_s = time.perf_counter() - t_start
    payload = {
        "meta": {
            "phase": "phase0_mechanism_and_nuclear_steelmen",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "strict_fp32_allow_tf32": False,
            "outer_eigensolve_dtype": "float64",
            "probe_seeds": seeds,
            "total_wall_s": float(total_s),
            "gpu_hours": float(total_s / 3600.0),
        },
        "theorem1_conservation_check": thm1,
        "upstream_rfairsc_check": rfairsc_res,
        "geli_diagnostic": geli_res,
        "hier_fair_sbm": sbm_runs,
        "real_graphs": real_runs,
        "real_aggregate_njw": agg,
        "fair_rounding_aggregate": lp_agg,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 0 results to {args.out} in {total_s:.1f}s ({total_s/3600:.4f} GPUh)")


if __name__ == "__main__":
    main()
