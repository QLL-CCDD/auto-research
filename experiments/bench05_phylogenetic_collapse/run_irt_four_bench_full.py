#!/usr/bin/env python3
"""
BENCH-05 Track B Full Four-Benchmark Grand Slam (0-GPU, FP64):
  1. LiveBench (Frontier General LLMs: Coding + Language + Instruction Following)
  2. RewardBench 2 (174 open models x 1,865 items; + 188 incl. GPT-4.1/Claude-4/Gemini-2.5 on 1,763 shared items)
  3. RewardBench 1 (151 real models x 2,985 items)
  4. PSN-IRT (12 models x 41,871 multi-benchmark items)

Delivers:
  - Table 1: Cross-Benchmark N_eff Collapse, Clone Absorption Paradox (1PL & 2PL), Black-Box Lineage Recovery (AUROC/NMI/ARI)
  - Table 2: Veto-1 Six-Method Grand Slam (Standard IRT, Naive Residual Inv-W, Hard-Dedup, 1-Line Degree Inv-W,
             Oracle Family Inv-W, Ours Black-Box Iterative-GLS) across 1PL, 2PL (a_i & b_i), and Forced-Ceiling Mislabel LRT
  - Table 3: Real Clone-Injection Stress Curves across LiveBench, RB2, and RB1.
Strictly UTF-8 no-BOM JSON output; zero synthetic toys.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy import optimize, special, stats
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score

BASE = Path(r"c:\Users\33539\Desktop\auto\auto-research\experiments\bench05_phylogenetic_collapse")
DATA_DIR = BASE / "data"
OUT_DIR = BASE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def infer_lineage_general(name: str) -> str:
    s = name.lower()
    if "gpt-" in s or "chatgpt" in s or s.startswith("o1") or s.startswith("o3") or "openai/" in s:
        return "openai"
    if "claude" in s or "anthropic/" in s:
        return "anthropic"
    if "gemini" in s or "gemma" in s or "google/" in s:
        return "google"
    if "deepseek" in s:
        return "deepseek"
    if "qwen" in s or "qwq" in s or "skywork-vl" in s:
        return "qwen"
    if "llama" in s or "tulu" in s or "hermes" in s or "dracarys" in s or "nemotron" in s or "eurus" in s or "armo" in s or "athene" in s or "starling" in s or "ultra" in s:
        return "llama"
    if "mistral" in s or "mixtral" in s or "zephyr" in s or "codestral" in s or "ministral" in s or "pixtral" in s or "matter" in s:
        return "mistral"
    if "pythia" in s or "oasst" in s:
        return "pythia"
    if "beaver" in s:
        return "beaver"
    if "deberta" in s:
        return "deberta"
    if "phi-" in s or "phi3" in s or "phi4" in s:
        return "phi"
    if "command-r" in s or "cohere" in s or "aya" in s:
        return "cohere"
    if "nova" in s or "amazon" in s:
        return "amazon"
    if "yi-" in s or "01-ai" in s:
        return "yi"
    if "internlm" in s:
        return "internlm"
    if "glm" in s:
        return "glm"
    if "grok" in s:
        return "xai"
    if "jamba" in s:
        return "ai21"
    if "reka" in s:
        return "reka"
    return "other"


def fit_1pl_irt_weighted(Y: np.ndarray, weights: np.ndarray, n_iter: int = 35) -> tuple[np.ndarray, np.ndarray]:
    """Weighted 1PL Rasch IRT via Newton-Raphson."""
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


def fit_2pl_irt_weighted(Y: np.ndarray, weights: np.ndarray, n_iter: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Weighted 2PL IRT: P(Y_mi = 1) = sigmoid(a_i * theta_m - d_i), with item difficulty b_i = d_i / a_i.
    Uses alternating damped Newton-Raphson with mild Gaussian prior on log(a_i) / a_i and d_i for numerical stability.
    """
    N, M = Y.shape
    w = weights / np.mean(weights)
    theta, b_init = fit_1pl_irt_weighted(Y, weights, n_iter=20)
    # Standardize theta to weighted mean 0, weighted std 1
    th_sd = math.sqrt(max(1e-4, float(np.average(theta ** 2, weights=w))))
    theta = theta / th_sd
    a = np.ones(M, dtype=np.float64)
    d = b_init / th_sd

    lam_a = 0.05  # prior around a=1.0
    lam_d = 0.02
    lam_th = 0.02
    for _ in range(n_iter):
        # 1) Update (a_i, d_i) jointly per item via 2x2 Newton step (vectorized across all M items!)
        Z = theta[:, None] * a[None, :] - d[None, :]
        P = special.expit(Z)
        W = P * (1.0 - P)
        E = Y - P  # (N, M)

        # Gradients of log-likelihood wrt a_i and d_i
        ga = np.sum(w[:, None] * E * theta[:, None], axis=0) - lam_a * (a - 1.0)
        gd = np.sum(w[:, None] * (-E), axis=0) - lam_d * d

        # Negative Hessian entries (positive definite): H_aa, H_dd, H_ad
        Haa = np.sum(w[:, None] * W * (theta[:, None] ** 2), axis=0) + lam_a
        Hdd = np.sum(w[:, None] * W, axis=0) + lam_d
        Had = np.sum(w[:, None] * W * (-theta[:, None]), axis=0)

        det = np.maximum(1e-6, Haa * Hdd - Had * Had)
        da = (Hdd * ga - Had * gd) / det
        dd = (-Had * ga + Haa * gd) / det
        a = np.clip(a + 0.7 * da, 0.15, 4.0)
        d = np.clip(d + 0.7 * dd, -6.0, 6.0)

        # 2) Update theta_m
        Z = theta[:, None] * a[None, :] - d[None, :]
        P = special.expit(Z)
        W = P * (1.0 - P)
        g_th = np.sum((Y - P) * a[None, :], axis=1) - lam_th * theta
        h_th = np.sum(W * (a[None, :] ** 2), axis=1) + lam_th
        theta = np.clip(theta + 0.7 * g_th / h_th, -4.5, 4.5)
        theta -= np.average(theta, weights=w)
        th_sd = math.sqrt(max(1e-4, float(np.average(theta ** 2, weights=w))))
        theta /= th_sd
        a = np.clip(a * th_sd, 0.15, 4.0)

    b_eff = np.clip(d / np.maximum(0.25, a), -6.0, 6.0)
    return theta, a, b_eff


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


def solve_simplex_gls(C: np.ndarray, ridge: float = 0.05) -> np.ndarray:
    """Solve min_{w >= 0, sum w = 1} w^T (C + ridge*I) w, scaled to mean 1."""
    N = C.shape[0]
    A = C + ridge * np.eye(N)
    # Fast analytical unconstrained check first; if all positive, exact closed form!
    w_unc = np.linalg.solve(A, np.ones(N))
    if np.all(w_unc > 0):
        return w_unc / np.mean(w_unc)
    res = optimize.minimize(
        lambda x: 0.5 * float(x @ A @ x),
        np.ones(N) / N,
        jac=lambda x: A @ x,
        bounds=[(0.0, 1.0)] * N,
        constraints={"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0), "jac": lambda x: np.ones(N)},
        method="SLSQP",
        options={"maxiter": 300, "ftol": 1e-9},
    )
    w = np.clip(res.x, 1e-4, None)
    return w / np.mean(w)


def compute_all_six_weights(Y: np.ndarray, fams: list[str], ridge: float = 0.05) -> dict[str, np.ndarray]:
    """Compute all 6 weighting schemes for the Veto-1 Grand Slam PK."""
    N = Y.shape[0]
    # Raw response correlation
    C_raw = np.nan_to_num(np.corrcoef(Y), nan=0.0)
    np.fill_diagonal(C_raw, 1.0)
    C_raw_pos = np.clip(C_raw, 0.0, 1.0)

    # 1. Standard equal weight
    w_std = np.ones(N, dtype=np.float64)

    # 2. Naive Standard-IRT Residual Inverse-Weighting (vulnerable to Clone Absorption Paradox!)
    th_s, b_s = fit_1pl_irt_weighted(Y, w_std, n_iter=25)
    P_s = special.expit(th_s[:, None] - b_s[None, :])
    R_s = (Y - P_s) / np.sqrt(np.clip(P_s * (1.0 - P_s), 1e-3, 1.0))
    C_std_res = np.nan_to_num(np.corrcoef(R_s), nan=0.0)
    np.fill_diagonal(C_std_res, 1.0)
    w_naive_res = solve_simplex_gls(np.clip(C_std_res, 0.0, 1.0), ridge=0.10)

    # 3. Hard-Threshold Deduplication (greedy keep if max corr to kept <= 0.70)
    kept = []
    for i in range(N):
        if all(C_raw[i, j] <= 0.70 for j in kept):
            kept.append(i)
    w_dedup = np.full(N, 1e-4, dtype=np.float64)
    w_dedup[kept] = 1.0
    w_dedup = w_dedup / np.mean(w_dedup)

    # 4. 1-Line Degree Inverse Weight (strong Veto-1 trivial baseline: w_i = 1 / sum_j max(0, C_ij))
    deg = np.sum(C_raw_pos, axis=1)
    w_deg = 1.0 / np.maximum(1e-6, deg)
    w_deg = w_deg / np.mean(w_deg)

    # 5. Oracle Family-Inverse Weight (uses true human-annotated family labels!)
    fc = Counter(fams)
    w_ora = np.array([1.0 / fc[f] for f in fams], dtype=np.float64)
    w_ora = w_ora / np.mean(w_ora)

    # 6. OURS: Black-Box Iterative-GLS Phylogeny-IRT (ZERO family labels!)
    w_gls = solve_simplex_gls(C_raw_pos, ridge=ridge)
    for _ in range(3):
        th_g, b_g = fit_1pl_irt_weighted(Y, w_gls, n_iter=25)
        P_g = special.expit(th_g[:, None] - b_g[None, :])
        R_g = (Y - P_g) / np.sqrt(np.clip(P_g * (1.0 - P_g), 1e-3, 1.0))
        C_res_g = np.nan_to_num(np.corrcoef(R_g), nan=0.0)
        np.fill_diagonal(C_res_g, 1.0)
        C_comb = np.clip(0.5 * C_raw + 0.5 * C_res_g, 0.0, 1.0)
        np.fill_diagonal(C_comb, 1.0)
        w_gls = solve_simplex_gls(C_comb, ridge=ridge)

    return {
        "Standard_IRT": w_std,
        "Naive_Res_InvW": w_naive_res,
        "Hard_Dedup_070": w_dedup,
        "Degree_InvW_1Line": w_deg,
        "Oracle_Family_InvW": w_ora,
        "Ours_BlackBox_GLS": w_gls,
    }


def spectral_n_eff(C: np.ndarray) -> float:
    eig = np.maximum(0.0, np.linalg.eigvalsh(C))
    return float((np.sum(eig) ** 2) / max(1e-12, np.sum(eig ** 2)))


def audit_benchmark(name: str, models: list[str], Y: np.ndarray, do_stress_curve: bool = True) -> dict[str, Any]:
    N, M = Y.shape
    fams = [infer_lineage_general(m) for m in models]
    fam_counts = dict(Counter(fams))

    # --- Part 1: Phylogenetic Collapse & Clone Absorption Paradox (1PL & 2PL) ---
    C_raw = np.nan_to_num(np.corrcoef(Y), nan=0.0)
    np.fill_diagonal(C_raw, 1.0)
    neff_raw = spectral_n_eff(C_raw)

    th1, b1 = fit_1pl_irt_weighted(Y, np.ones(N))
    P1 = special.expit(th1[:, None] - b1[None, :])
    R1 = (Y - P1) / np.sqrt(np.clip(P1 * (1.0 - P1), 1e-3, 1.0))
    C_res1 = np.nan_to_num(np.corrcoef(R1), nan=0.0)
    np.fill_diagonal(C_res1, 1.0)
    neff_res1 = spectral_n_eff(C_res1)

    th2, a2, b2 = fit_2pl_irt_weighted(Y, np.ones(N))
    P2 = special.expit(th2[:, None] * a2[None, :] - (a2 * b2)[None, :])
    R2 = (Y - P2) / np.sqrt(np.clip(P2 * (1.0 - P2), 1e-3, 1.0))
    C_res2 = np.nan_to_num(np.corrcoef(R2), nan=0.0)
    np.fill_diagonal(C_res2, 1.0)
    neff_res2 = spectral_n_eff(C_res2)

    # Within vs Between family correlation & Black-Box Lineage Recovery (AUROC, NMI, ARI)
    triu_i, triu_j = np.triu_indices(N, k=1)
    same_fam_pair = np.array([fams[i] == fams[j] for i, j in zip(triu_i, triu_j)], dtype=bool)
    raw_pairs = C_raw[triu_i, triu_j]
    res1_pairs = C_res1[triu_i, triu_j]
    res2_pairs = C_res2[triu_i, triu_j]

    lineage_audit: dict[str, Any] = {}
    if np.sum(same_fam_pair) >= 5 and np.sum(~same_fam_pair) >= 5:
        w_raw = float(np.mean(raw_pairs[same_fam_pair]))
        b_raw = float(np.mean(raw_pairs[~same_fam_pair]))
        w_r1 = float(np.mean(res1_pairs[same_fam_pair]))
        b_r1 = float(np.mean(res1_pairs[~same_fam_pair]))
        w_r2 = float(np.mean(res2_pairs[same_fam_pair]))
        b_r2 = float(np.mean(res2_pairs[~same_fam_pair]))

        # Permutation p-value for within > between on raw corr
        rng = np.random.default_rng(20261213)
        f_arr = np.array(fams)
        obs_gap = w_raw - b_raw
        ge = 0
        for _ in range(1000):
            pf = rng.permutation(f_arr)
            sp = pf[triu_i] == pf[triu_j]
            if float(np.mean(raw_pairs[sp]) - np.mean(raw_pairs[~sp])) >= obs_gap:
                ge += 1
        perm_p = (ge + 1) / 1001.0

        # Black-box lineage recovery AUROC + Agglomerative clustering NMI/ARI (on models from families with >= 2 members)
        valid_fams = {f for f, c in fam_counts.items() if c >= 2 and f != "other"}
        v_idx = [i for i, f in enumerate(fams) if f in valid_fams]
        auroc_raw = float(roc_auc_score(same_fam_pair.astype(int), raw_pairs))
        auroc_r1 = float(roc_auc_score(same_fam_pair.astype(int), res1_pairs))

        nmi_val, ari_val = float("nan"), float("nan")
        if len(valid_fams) >= 3 and len(v_idx) >= 10:
            dist_v = np.clip(1.0 - C_raw[np.ix_(v_idx, v_idx)], 0.0, 2.0)
            np.fill_diagonal(dist_v, 0.0)
            cl = AgglomerativeClustering(n_clusters=len(valid_fams), metric="precomputed", linkage="average").fit(dist_v)
            true_l = [fams[i] for i in v_idx]
            nmi_val = float(normalized_mutual_info_score(true_l, cl.labels_))
            ari_val = float(adjusted_rand_score(true_l, cl.labels_))

        lineage_audit = {
            "within_fam_raw_corr": round(w_raw, 4),
            "between_fam_raw_corr": round(b_raw, 4),
            "raw_corr_gap_perm_p": round(perm_p, 5),
            "within_fam_std1pl_res_corr": round(w_r1, 4),
            "within_fam_std2pl_res_corr": round(w_r2, 4),
            "absorption_attenuation_1pl_x": round(w_raw / max(1e-4, abs(w_r1)), 2),
            "absorption_attenuation_2pl_x": round(w_raw / max(1e-4, abs(w_r2)), 2),
            "blackbox_lineage_pair_auroc_raw": round(auroc_raw, 4),
            "blackbox_lineage_pair_auroc_std_res": round(auroc_r1, 4),
            "blackbox_cluster_nmi": round(nmi_val, 4) if not math.isnan(nmi_val) else None,
            "blackbox_cluster_ari": round(ari_val, 4) if not math.isnan(ari_val) else None,
            "n_multi_member_families": len(valid_fams),
        }

    # --- Part 2: Veto-1 Six-Method Grand Slam (Balanced Uncloned Core vs Full Clone-Flooded Pool) ---
    grand_slam: dict[str, Any] = {}
    stress_curve: list[dict[str, Any]] = []
    if do_stress_curve and N >= 25:
        # Build balanced uncloned reference core: up to 2 diverse models per known family (preferring highest-variance / non-dev models)
        core_idx = []
        seen_f: dict[str, int] = {}
        # Prefer non-dev / canonical models first
        order_pref = sorted(range(N), key=lambda i: (1 if ("open_instruct_dev" in models[i] or "archangel" in models[i]) else 0, models[i]))
        for i in order_pref:
            f = fams[i]
            if f == "other":
                continue
            if seen_f.get(f, 0) < 2:
                core_idx.append(i)
                seen_f[f] = seen_f.get(f, 0) + 1
        extra_idx = [i for i in range(N) if i not in core_idx]
        # Order extras so largest families / dev clones inject first
        big_fams = {f for f, _ in Counter(fams).most_common(2)}
        extra_ordered = [i for i in extra_idx if fams[i] in big_fams] + [i for i in extra_idx if fams[i] not in big_fams]

        Y_core = Y[core_idx]
        w_core = np.ones(len(core_idx))
        th1_ref, b1_ref = fit_1pl_irt_weighted(Y_core, w_core)
        th2_ref, a2_ref, b2_ref = fit_2pl_irt_weighted(Y_core, w_core)
        dll_ref = forced_ceiling_delta_ll(Y_core, th1_ref, b1_ref, w_core)
        topK = min(100, M // 5)
        top_ref = set(np.argsort(-dll_ref)[:topK].tolist())

        # Full-pool 6-method Grand Slam on ALL N models!
        w_dict = compute_all_six_weights(Y, fams, ridge=0.05)
        err_1pl_by_m: dict[str, np.ndarray] = {}
        err_2pl_b_by_m: dict[str, np.ndarray] = {}
        err_2pl_a_by_m: dict[str, np.ndarray] = {}

        for mname, wm in w_dict.items():
            th1_m, b1_m = fit_1pl_irt_weighted(Y, wm)
            th2_m, a2_m, b2_m = fit_2pl_irt_weighted(Y, wm)
            dll_m = forced_ceiling_delta_ll(Y, th1_m, b1_m, wm)
            top_m = set(np.argsort(-dll_m)[:topK].tolist())

            e1 = np.abs(b1_m - b1_ref)
            e2b = np.abs(b2_m - b2_ref)
            e2a = np.abs(a2_m - a2_ref)
            err_1pl_by_m[mname] = e1
            err_2pl_b_by_m[mname] = e2b
            err_2pl_a_by_m[mname] = e2a

            jacc = len(top_m & top_ref) / len(top_m | top_ref)
            grand_slam[mname] = {
                "1pl_b_mae": round(float(np.mean(e1)), 4),
                "1pl_b_spearman": round(float(stats.spearmanr(b1_m, b1_ref).statistic), 4),
                "2pl_b_mae": round(float(np.mean(e2b)), 4),
                "2pl_a_mae": round(float(np.mean(e2a)), 4),
                "2pl_a_spearman": round(float(stats.spearmanr(a2_m, a2_ref).statistic), 4),
                f"mislabel_top{topK}_jaccard": round(jacc, 4),
                "mislabel_dll_spearman": round(float(stats.spearmanr(dll_m, dll_ref).statistic), 4),
            }

        # Paired significance tests: Ours_BlackBox_GLS vs Standard_IRT AND vs Degree_InvW_1Line (Veto-1!)
        _, p_1pl_vs_std = stats.ttest_1samp(err_1pl_by_m["Standard_IRT"] - err_1pl_by_m["Ours_BlackBox_GLS"], 0.0)
        _, p_1pl_vs_deg = stats.ttest_1samp(err_1pl_by_m["Degree_InvW_1Line"] - err_1pl_by_m["Ours_BlackBox_GLS"], 0.0)
        _, p_2plb_vs_std = stats.ttest_1samp(err_2pl_b_by_m["Standard_IRT"] - err_2pl_b_by_m["Ours_BlackBox_GLS"], 0.0)
        _, p_2plb_vs_deg = stats.ttest_1samp(err_2pl_b_by_m["Degree_InvW_1Line"] - err_2pl_b_by_m["Ours_BlackBox_GLS"], 0.0)
        _, p_2pla_vs_std = stats.ttest_1samp(err_2pl_a_by_m["Standard_IRT"] - err_2pl_a_by_m["Ours_BlackBox_GLS"], 0.0)
        _, p_2pla_vs_deg = stats.ttest_1samp(err_2pl_a_by_m["Degree_InvW_1Line"] - err_2pl_a_by_m["Ours_BlackBox_GLS"], 0.0)

        grand_slam["_paired_tests"] = {
            "core_n_models": len(core_idx),
            "full_n_models": N,
            "topK": topK,
            "1pl_gls_vs_std_p": float(f"{p_1pl_vs_std:.3e}"),
            "1pl_gls_vs_deg1line_p": float(f"{p_1pl_vs_deg:.3e}"),
            "2pl_b_gls_vs_std_p": float(f"{p_2plb_vs_std:.3e}"),
            "2pl_b_gls_vs_deg1line_p": float(f"{p_2plb_vs_deg:.3e}"),
            "2pl_a_gls_vs_std_p": float(f"{p_2pla_vs_std:.3e}"),
            "2pl_a_gls_vs_deg1line_p": float(f"{p_2pla_vs_deg:.3e}"),
        }

        # Stress curve (6 points from k=0 to len(extra_ordered))
        max_k = len(extra_ordered)
        ks = sorted(set([0, max(1, max_k // 8), max(1, max_k // 4), max(1, max_k // 2), max(1, (3 * max_k) // 4), max_k]))
        for k in ks:
            sub = core_idx + extra_ordered[:k]
            Ys = Y[sub]
            fs = [fams[i] for i in sub]
            Cs = np.nan_to_num(np.corrcoef(Ys), nan=0.0); np.fill_diagonal(Cs, 1.0)
            neff_s = spectral_n_eff(Cs)
            wd = compute_all_six_weights(Ys, fs, ridge=0.05)
            row_sc: dict[str, Any] = {"k": k, "N": len(sub), "neff_ratio": round(neff_s / len(sub), 4)}
            for mk in ["Standard_IRT", "Degree_InvW_1Line", "Oracle_Family_InvW", "Ours_BlackBox_GLS"]:
                th_k, b_k = fit_1pl_irt_weighted(Ys, wd[mk], n_iter=25)
                dll_k = forced_ceiling_delta_ll(Ys, th_k, b_k, wd[mk])
                tk = set(np.argsort(-dll_k)[:topK].tolist())
                row_sc[f"{mk}_mae"] = round(float(np.mean(np.abs(b_k - b1_ref))), 4)
                row_sc[f"{mk}_jacc"] = round(len(tk & top_ref) / len(tk | top_ref), 4)
            stress_curve.append(row_sc)

    return {
        "benchmark": name,
        "N_models": N,
        "M_items": M,
        "family_counts": fam_counts,
        "raw_N_eff": round(neff_raw, 3),
        "raw_N_eff_ratio": round(neff_raw / N, 4),
        "std_1pl_res_N_eff": round(neff_res1, 3),
        "std_1pl_res_N_eff_ratio": round(neff_res1 / N, 4),
        "std_2pl_res_N_eff": round(neff_res2, 3),
        "std_2pl_res_N_eff_ratio": round(neff_res2 / N, 4),
        "lineage_and_absorption": lineage_audit,
        "grand_slam_6methods": grand_slam,
        "stress_curve": stress_curve,
    }


def load_livebench_matrix() -> tuple[list[str], np.ndarray]:
    lb_pq = DATA_DIR / "livebench_raw" / "data__leaderboard-00000-of-00001.parquet"
    t = pq.read_table(lb_pq)
    ms = t["model"].to_pylist()
    qs = t["question_id"].to_pylist()
    scs = t["score"].to_pylist()
    # Deduplicate (model, question_id) keeping last entry; binarize score >= 0.5 (LiveBench scores mostly 0/1)
    by_m: dict[str, dict[Any, int]] = {}
    for m, q, s in zip(ms, qs, scs):
        if s is None:
            continue
        by_m.setdefault(m, {})[q] = 1 if float(s) >= 0.5 else 0
    # Find common question intersection across all models with >= 400 answered questions
    cand_models = sorted([m for m, d in by_m.items() if len(d) >= 400])
    common_qs = set.intersection(*(set(by_m[m].keys()) for m in cand_models))
    # If intersection is slightly smaller due to 1-2 odd models, pick questions present in >= 95% of cand_models and models covering all of them
    q_freq = Counter(q for m in cand_models for q in by_m[m])
    thresh = int(0.90 * len(cand_models))
    core_qs = sorted([q for q, c in q_freq.items() if c >= thresh])
    valid_models = sorted([m for m in cand_models if all(q in by_m[m] for q in core_qs)])
    Y = np.array([[by_m[m][q] for q in core_qs] for m in valid_models], dtype=np.float64)
    return valid_models, Y


def main() -> None:
    results: dict[str, Any] = {"experiment": "bench05_four_benchmark_grand_slam"}

    # 1. LiveBench (General Frontier LLMs)
    lb_models, Y_lb = load_livebench_matrix()
    print(f"[1/4] Auditing LiveBench ({len(lb_models)} frontier LLMs x {Y_lb.shape[1]} shared items)...")
    results["LiveBench"] = audit_benchmark("LiveBench (Frontier LLMs)", lb_models, Y_lb, do_stress_curve=True)

    # 2. RewardBench 2 (174 full-1865 open models + 188 incl. GPT-4.1/Claude-4/Gemini-2.5 on 1763 shared items)
    rb2 = json.loads((DATA_DIR / "rb2_all_binary.json").read_text(encoding="utf-8"))
    rb2_models_all = sorted(rb2["models"].keys())
    # Identify the 174 models without closed-model skipped subset (actually detect exact 102 cols where closed models all had None)
    # In our patch we set None->0 for those 14 closed models; exclude the exact 102 subset='Ties' items when analyzing ALL 188!
    subsets2 = rb2["meta"]["subset"]
    non_ties_mask = np.array([str(s).lower() != "ties" for s in subsets2], dtype=bool)
    Y_rb2_188 = np.array([rb2["models"][m] for m in rb2_models_all], dtype=np.float64)[:, non_ties_mask]
    print(f"[2/4] Auditing RewardBench 2 ALL ({len(rb2_models_all)} models incl. closed x {Y_rb2_188.shape[1]} non-Ties items)...")
    results["RewardBench2_188"] = audit_benchmark("RewardBench 2 (188 models, open+closed)", rb2_models_all, Y_rb2_188, do_stress_curve=True)

    # 3. RewardBench 1 (151 real models x 2,985 items)
    rb1 = json.loads((DATA_DIR / "rb1_all_binary.json").read_text(encoding="utf-8"))
    rb1_models = sorted(rb1["models"].keys())
    Y_rb1 = np.array([rb1["models"][m] for m in rb1_models], dtype=np.float64)
    print(f"[3/4] Auditing RewardBench 1 ({len(rb1_models)} models x {Y_rb1.shape[1]} items)...")
    results["RewardBench1_151"] = audit_benchmark("RewardBench 1 (151 models)", rb1_models, Y_rb1, do_stress_curve=True)

    # 4. PSN-IRT (12 models x 41,871 items)
    psn_rows = []
    with open(DATA_DIR / "psn_combine.csv", "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            psn_rows.append([float(x) for x in row])
    Y_psn = np.array(psn_rows, dtype=np.float64)
    if Y_psn.shape[0] > Y_psn.shape[1]:
        Y_psn = Y_psn.T
    print(f"[4/4] Auditing PSN-IRT ({Y_psn.shape[0]} models x {Y_psn.shape[1]} items)...")
    results["PSN_IRT_41871"] = audit_benchmark("PSN-IRT (11 Benchmarks)", [f"model_{i}" for i in range(Y_psn.shape[0])], Y_psn, do_stress_curve=False)

    out_path = OUT_DIR / "irt_four_bench_full.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ TABLE 1: FOUR-BENCHMARK PHYLOGENETIC COLLAPSE & CLONE ABSORPTION ================")
    for key in ["LiveBench", "RewardBench2_188", "RewardBench1_151", "PSN_IRT_41871"]:
        r = results[key]
        la = r["lineage_and_absorption"]
        print(
            f"{key:18s} | N={r['N_models']:3d}, M={r['M_items']:5d} | "
            f"Raw Neff={r['raw_N_eff']:5.2f} ({r['raw_N_eff_ratio']*100:4.1f}%) | "
            f"Std1PL_Res Neff={r['std_1pl_res_N_eff_ratio']*100:4.1f}% | "
            f"Std2PL_Res Neff={r['std_2pl_res_N_eff_ratio']*100:4.1f}% | "
            f"LinAUROC={la.get('blackbox_lineage_pair_auroc_raw')} NMI={la.get('blackbox_cluster_nmi')} ARI={la.get('blackbox_cluster_ari')}"
        )

    print("\n================ TABLE 2: VETO-1 SIX-METHOD GRAND SLAM (1PL + 2PL + MISLABEL) ================")
    for key in ["LiveBench", "RewardBench2_188", "RewardBench1_151"]:
        gs = results[key]["grand_slam_6methods"]
        pt = gs["_paired_tests"]
        tk = pt["topK"]
        print(f"\n--- {key} (Core={pt['core_n_models']} -> Full={pt['full_n_models']}) ---")
        print(f"{'Method':22s} | {'1PL_MAE':7s} | {'1PL_rho':7s} | {'2PL_bMAE':8s} | {'2PL_aMAE':8s} | {'2PL_aRho':8s} | {'TopK_Jac':8s}")
        for m in ["Standard_IRT", "Naive_Res_InvW", "Hard_Dedup_070", "Degree_InvW_1Line", "Oracle_Family_InvW", "Ours_BlackBox_GLS"]:
            d = gs[m]
            print(
                f"{m:22s} | {d['1pl_b_mae']:7.4f} | {d['1pl_b_spearman']:7.4f} | {d['2pl_b_mae']:8.4f} | "
                f"{d['2pl_a_mae']:8.4f} | {d['2pl_a_spearman']:8.4f} | {d[f'mislabel_top{tk}_jaccard']:8.4f}"
            )
        print("  Paired p-values (Ours vs Std / vs 1-Line Degree):", pt)


if __name__ == "__main__":
    main()
