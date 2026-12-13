#!/usr/bin/env python3
"""
BENCH-05 Deep Verification (0-GPU): The Clone Absorption Paradox & Iterative Black-Box GLS Phylogeny-IRT.
Tests on 100% real RewardBench 2 (48 real multi-family models x 1,865 items) + PSN-IRT (12 x 41,871):
  1) Demonstrates the Clone Absorption Paradox: standard IRT hides clone correlation inside hijacked b_i,
     whereas raw response correlation / iterative GLS exposes true N_eff << N!
  2) Real Clone-Injection Stress Curve (k = 0, 2, 4, 8, 14, 24 real sibling models added to a balanced 12-model core):
     Compares Standard IRT vs Oracle-Family-Weighted IRT vs Pure Black-Box Iterative-GLS Phylogeny-IRT
     (ZERO family labels!) on recovering balanced item difficulties (MAE, Spearman) and Top-100 mislabel alerts (Jaccard).
  3) Cross-checks against Writer/IRT-mislabeled-items (1,001 real audited items).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy import special, stats

BASE = Path(r"c:\Users\33539\Desktop\auto\auto-research\experiments\bench05_phylogenetic_collapse")
DATA_DIR = BASE / "data"
OUT_DIR = BASE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def infer_rb2_family(name: str) -> str:
    s = name.lower()
    if "qwen" in s or "skywork-vl" in s:
        return "qwen"
    if "llama" in s or "tulu" in s:
        return "llama"
    if "gemma" in s:
        return "gemma"
    if "pythia" in s:
        return "pythia"
    if "beaver" in s:
        return "beaver"
    if "deberta" in s:
        return "deberta"
    if "starling" in s:
        return "starling"
    return "other"


def fit_1pl_irt_weighted(Y: np.ndarray, weights: np.ndarray, n_iter: int = 35) -> tuple[np.ndarray, np.ndarray]:
    w = weights / np.mean(weights)
    p_m = np.clip(np.mean(Y, axis=1), 0.02, 0.98)
    theta = np.log(p_m / (1.0 - p_m))
    theta -= np.average(theta, weights=w)
    p_i = np.clip(np.average(Y, axis=0, weights=w), 0.02, 0.98)
    b = -np.log(p_i / (1.0 - p_i))
    lam = 1e-2
    for _ in range(n_iter):
        P = special.expit(theta[:, None] - b[None, :])
        W = P * (1.0 - P)
        g_b = np.sum(w[:, None] * (P - Y), axis=0) - lam * b
        h_b = np.sum(w[:, None] * W, axis=0) + lam
        b = np.clip(b + g_b / h_b, -6.0, 6.0)
        P = special.expit(theta[:, None] - b[None, :])
        W = P * (1.0 - P)
        g_th = np.sum(Y - P, axis=1) - lam * theta
        h_th = np.sum(W, axis=1) + lam
        theta = np.clip(theta + g_th / h_th, -6.0, 6.0)
        theta -= np.average(theta, weights=w)
    return theta, b


def forced_ceiling_delta_ll(Y: np.ndarray, theta: np.ndarray, b: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w = weights / np.sum(weights)
    P = np.clip(special.expit(theta[:, None] - b[None, :]), 1e-6, 1.0 - 1e-6)
    ll_base = np.sum(w[:, None] * (Y * np.log(P) + (1.0 - Y) * np.log(1.0 - P)), axis=0)
    best_ll = ll_base.copy()
    for c in np.linspace(0.05, 1.0, 40):
        Pc = np.clip(c * P, 1e-6, 1.0 - 1e-6)
        ll_c = np.sum(w[:, None] * (Y * np.log(Pc) + (1.0 - Y) * np.log(1.0 - Pc)), axis=0)
        best_ll = np.maximum(best_ll, ll_c)
    return np.maximum(0.0, best_ll - ll_base)


def blackbox_phylo_weights_gls(Y: np.ndarray, ridge: float = 0.05, n_outer: int = 3) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Pure black-box phylogenetic inverse-covariance weighting (ZERO family labels!):
      1) Compute pairwise raw response correlation matrix C_raw = Corr(Y) (NOT hijacked by standard b_i!).
         Also solve non-negative inverse-covariance weights w = argmin_w w^T (C + ridge*I) w  s.t. sum(w)=N, w>=0.
      2) Refine via iterative GLS on residual correlation around the phylogeny-weighted IRT fit (breaks clone absorption!).
    """
    N = Y.shape[0]
    C = np.nan_to_num(np.corrcoef(Y), nan=0.0)
    np.fill_diagonal(C, 1.0)
    eig = np.maximum(0.0, np.linalg.eigvalsh(C))
    n_eff_raw = float((np.sum(eig) ** 2) / np.sum(eig ** 2))

    # Minimum-variance portfolio (GLS BLUE) weights over C_raw + ridge*I (projected onto simplex w >= 0)
    from scipy.optimize import minimize

    def solve_gls_weights(M_cov: np.ndarray, reg: float) -> np.ndarray:
        A = M_cov + reg * np.eye(N)
        res = minimize(
            lambda x: 0.5 * float(x @ A @ x),
            np.ones(N) / N,
            jac=lambda x: A @ x,
            bounds=[(0.0, 1.0)] * N,
            constraints={"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0), "jac": lambda x: np.ones(N)},
            method="SLSQP",
        )
        w = np.clip(res.x, 1e-4, None)
        return w / np.mean(w)

    w = solve_gls_weights(C, ridge)
    # Iterative refinement using weighted-IRT residuals (prevents clones from absorbing their own residuals!)
    for _ in range(n_outer):
        th, b = fit_1pl_irt_weighted(Y, w, n_iter=25)
        P = special.expit(th[:, None] - b[None, :])
        R = (Y - P) / np.sqrt(np.clip(P * (1.0 - P), 1e-3, 1.0))
        # Combine raw phylogenetic agreement (0.5) + weighted-IRT residual correlation (0.5)
        C_res = np.nan_to_num(np.corrcoef(R), nan=0.0)
        np.fill_diagonal(C_res, 1.0)
        # Positive-part similarity kernel (clones share positive raw + positive residual correlation)
        C_pos = np.clip(0.5 * C + 0.5 * C_res, 0.0, 1.0)
        np.fill_diagonal(C_pos, 1.0)
        w = solve_gls_weights(C_pos, ridge)

    return w, n_eff_raw, C


def main() -> None:
    rb2 = json.loads((DATA_DIR / "rb2_compact_scores.json").read_text(encoding="utf-8"))
    models = sorted(rb2.keys())
    n_m = len(models)
    n_items = len(rb2[models[0]]["data"]["results"])
    Y = np.zeros((n_m, n_items), dtype=np.float64)
    for i, m in enumerate(models):
        Y[i] = np.array([1.0 if float(v) >= 0.999 else 0.0 for v in rb2[m]["data"]["results"]], dtype=np.float64)
    fams = [infer_rb2_family(m) for m in models]

    # 1. Clone Absorption Paradox diagnostics: raw Corr(Y) vs standard-IRT residual Corr(R_std)
    w_gls, neff_raw, C_raw = blackbox_phylo_weights_gls(Y, ridge=0.05, n_outer=3)
    th_std, b_std = fit_1pl_irt_weighted(Y, np.ones(n_m))
    P_std = special.expit(th_std[:, None] - b_std[None, :])
    R_std = (Y - P_std) / np.sqrt(np.clip(P_std * (1.0 - P_std), 1e-3, 1.0))
    C_std_res = np.nan_to_num(np.corrcoef(R_std), nan=0.0)
    np.fill_diagonal(C_std_res, 1.0)
    eig_std = np.maximum(0.0, np.linalg.eigvalsh(C_std_res))
    neff_std_res = float((np.sum(eig_std) ** 2) / np.sum(eig_std ** 2))

    # Correlation inside the 14 open_instruct_dev Qwen clones vs across distinct families!
    is_clone = np.array(["open_instruct_dev" in m for m in models], dtype=bool)
    clone_idx = np.where(is_clone)[0]
    raw_clone_pairs = [C_raw[i, j] for a, i in enumerate(clone_idx) for j in clone_idx[a + 1 :]]
    std_clone_pairs = [C_std_res[i, j] for a, i in enumerate(clone_idx) for j in clone_idx[a + 1 :]]
    raw_within = [C_raw[i, j] for i in range(n_m) for j in range(i + 1, n_m) if fams[i] == fams[j]]
    raw_between = [C_raw[i, j] for i in range(n_m) for j in range(i + 1, n_m) if fams[i] != fams[j]]

    # Balanced uncloned core (12 diverse models: <= 2 per family, 0 open_instruct_dev clones)
    core_idx = []
    seen: dict[str, int] = {}
    for i, m in enumerate(models):
        if "open_instruct_dev" in m:
            continue
        f = fams[i]
        if seen.get(f, 0) < 2:
            core_idx.append(i)
            seen[f] = seen.get(f, 0) + 1
    extra_idx = [i for i in range(n_m) if i not in core_idx]
    # Order extra_idx so the 14 Qwen open_instruct_dev clones come first, then extra Llama/Qwen siblings
    extra_clones_first = [i for i in extra_idx if "open_instruct_dev" in models[i]] + [i for i in extra_idx if "open_instruct_dev" not in models[i]]

    # Ground-truth reference on balanced core
    Y_core = Y[core_idx]
    th_ref, b_ref = fit_1pl_irt_weighted(Y_core, np.ones(len(core_idx)))
    dll_ref = forced_ceiling_delta_ll(Y_core, th_ref, b_ref, np.ones(len(core_idx)))
    top100_ref = set(np.argsort(-dll_ref)[:100].tolist())

    # 2. Real Clone-Injection Stress Curve: k = 0, 4, 8, 14, 24, 36 real sibling models injected!
    stress_curve = []
    for k in [0, 4, 8, 14, 24, 36]:
        sub_idx = core_idx + extra_clones_first[:k]
        Ys = Y[sub_idx]
        fams_s = [fams[i] for i in sub_idx]
        ns = len(sub_idx)

        # (a) Standard equal-weight IRT
        th_s, b_s = fit_1pl_irt_weighted(Ys, np.ones(ns))
        dll_s = forced_ceiling_delta_ll(Ys, th_s, b_s, np.ones(ns))
        top100_s = set(np.argsort(-dll_s)[:100].tolist())

        # (b) Oracle family-inverse weight (1 / count_in_family)
        fc = {f: fams_s.count(f) for f in set(fams_s)}
        w_ora = np.array([1.0 / fc[f] for f in fams_s], dtype=np.float64)
        w_ora = w_ora / np.mean(w_ora)
        th_o, b_o = fit_1pl_irt_weighted(Ys, w_ora)
        dll_o = forced_ceiling_delta_ll(Ys, th_o, b_o, w_ora)
        top100_o = set(np.argsort(-dll_o)[:100].tolist())

        # (c) Pure Black-Box Iterative-GLS Phylogeny-IRT (ZERO family labels!)
        w_bb, neff_s, _ = blackbox_phylo_weights_gls(Ys, ridge=0.05, n_outer=3)
        th_g, b_g = fit_1pl_irt_weighted(Ys, w_bb)
        dll_g = forced_ceiling_delta_ll(Ys, th_g, b_g, w_bb)
        top100_g = set(np.argsort(-dll_g)[:100].tolist())

        # Paired test MAE_std vs MAE_bb
        d_mae = np.abs(b_s - b_ref) - np.abs(b_g - b_ref)
        _, p_mae = stats.ttest_1samp(d_mae, 0.0) if k > 0 else (0.0, 1.0)

        def jacc(a: set[int], b: set[int]) -> float:
            return len(a & b) / len(a | b)

        stress_curve.append(
            {
                "k_injected_siblings": k,
                "total_models_N": ns,
                "raw_N_eff": round(neff_s, 3),
                "raw_N_eff_ratio": round(neff_s / ns, 4),
                "std_b_mae": round(float(np.mean(np.abs(b_s - b_ref))), 4),
                "oracle_b_mae": round(float(np.mean(np.abs(b_o - b_ref))), 4),
                "blackbox_gls_b_mae": round(float(np.mean(np.abs(b_g - b_ref))), 4),
                "gls_mae_reduction_vs_std_pct": round(100.0 * (float(np.mean(np.abs(b_s - b_ref))) - float(np.mean(np.abs(b_g - b_ref)))) / max(1e-9, float(np.mean(np.abs(b_s - b_ref)))), 2) if k > 0 else 0.0,
                "gls_vs_std_p": float(f"{p_mae:.2e}"),
                "std_b_spearman": round(float(stats.spearmanr(b_s, b_ref).statistic), 4),
                "oracle_b_spearman": round(float(stats.spearmanr(b_o, b_ref).statistic), 4),
                "blackbox_gls_b_spearman": round(float(stats.spearmanr(b_g, b_ref).statistic), 4),
                "std_top100_mislabel_jaccard": round(jacc(top100_s, top100_ref), 4),
                "oracle_top100_mislabel_jaccard": round(jacc(top100_o, top100_ref), 4),
                "blackbox_gls_top100_mislabel_jaccard": round(jacc(top100_g, top100_ref), 4),
                "std_dll_spearman": round(float(stats.spearmanr(dll_s, dll_ref).statistic), 4),
                "blackbox_gls_dll_spearman": round(float(stats.spearmanr(dll_g, dll_ref).statistic), 4),
            }
        )

    # 3. PSN-IRT raw correlation N_eff check (12 models x 41,871 items)
    psn_rows = []
    with open(DATA_DIR / "psn_combine.csv", "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            psn_rows.append([float(x) for x in row])
    Y_psn = np.array(psn_rows, dtype=np.float64)
    if Y_psn.shape[0] > Y_psn.shape[1]:
        Y_psn = Y_psn.T
    C_psn_raw = np.nan_to_num(np.corrcoef(Y_psn), nan=0.0)
    np.fill_diagonal(C_psn_raw, 1.0)
    eig_psn = np.maximum(0.0, np.linalg.eigvalsh(C_psn_raw))
    neff_psn_raw = float((np.sum(eig_psn) ** 2) / np.sum(eig_psn ** 2))

    # 4. Inspect Writer/IRT-mislabeled-items breakdown
    tw = pq.read_table(DATA_DIR / "writer_irt_mislabeled.parquet")
    benches = tw["benchmark"].to_pylist()
    wlabels = tw["weak_ref_label"].to_pylist()
    flagged = tw["flagged_by_delta_li_gt_0"].to_pylist()
    n_flag = sum(1 for x in flagged if x)
    n_disagree = sum(1 for f, l in zip(flagged, wlabels) if f and l != "mislabel")

    out = {
        "experiment": "bench05_clone_absorption_and_gls_deep_audit",
        "clone_absorption_paradox_48_models": {
            "raw_N_eff": round(neff_raw, 3),
            "raw_N_eff_ratio": round(neff_raw / n_m, 4),
            "std_irt_residual_N_eff": round(neff_std_res, 3),
            "std_irt_residual_N_eff_ratio": round(neff_std_res / n_m, 4),
            "qwen14_clones_raw_corr_mean": round(float(np.mean(raw_clone_pairs)), 4),
            "qwen14_clones_std_irt_residual_corr_mean": round(float(np.mean(std_clone_pairs)), 4),
            "within_family_raw_corr_mean": round(float(np.mean(raw_within)), 4),
            "between_family_raw_corr_mean": round(float(np.mean(raw_between)), 4),
            "blackbox_gls_weight_clones_mean": round(float(np.mean(w_gls[is_clone])), 4),
            "blackbox_gls_weight_nonclones_mean": round(float(np.mean(w_gls[~is_clone])), 4),
            "blackbox_gls_clone_downweight_ratio": round(float(np.mean(w_gls[~is_clone])) / max(1e-6, float(np.mean(w_gls[is_clone]))), 3),
        },
        "real_clone_injection_stress_curve": stress_curve,
        "psn_irt_41871_raw_N_eff": round(neff_psn_raw, 3),
        "psn_irt_41871_raw_N_eff_ratio": round(neff_psn_raw / Y_psn.shape[0], 4),
        "writer_1001_flagged_total": n_flag,
        "writer_1001_flagged_not_mislabel": n_disagree,
    }
    out_path = OUT_DIR / "gateA_clone_absorption_gls.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ CLONE ABSORPTION PARADOX (48 REAL MODELS x 1,865 ITEMS) ================")
    for k, v in out["clone_absorption_paradox_48_models"].items():
        print(f"  {k:45s}: {v}")
    print(f"  PSN-IRT (12 x 41,871) raw N_eff = {out['psn_irt_41871_raw_N_eff']} / 12 ({out['psn_irt_41871_raw_N_eff_ratio']*100:.1f}%)")
    print("\n================ REAL CLONE-INJECTION STRESS CURVE (12 CORE + k REAL SIBLINGS) ================")
    print(f"{'k':>3s} | {'N':>2s} | {'Neff/N':>6s} | {'StdMAE':>6s} | {'OraMAE':>6s} | {'GLSMAE':>6s} | {'Red%':>6s} | {'StdJac':>6s} | {'OraJac':>6s} | {'GLSJac':>6s}")
    for r in stress_curve:
        print(
            f"{r['k_injected_siblings']:3d} | {r['total_models_N']:2d} | {r['raw_N_eff_ratio']:6.3f} | "
            f"{r['std_b_mae']:6.4f} | {r['oracle_b_mae']:6.4f} | {r['blackbox_gls_b_mae']:6.4f} | "
            f"{r['gls_mae_reduction_vs_std_pct']:+6.1f} | {r['std_top100_mislabel_jaccard']:6.4f} | "
            f"{r['oracle_top100_mislabel_jaccard']:6.4f} | {r['blackbox_gls_top100_mislabel_jaccard']:6.4f}"
        )


if __name__ == "__main__":
    main()
