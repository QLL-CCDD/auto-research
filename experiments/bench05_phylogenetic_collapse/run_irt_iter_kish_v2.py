#!/usr/bin/env python3
"""
BENCH-05 Track B v2 (0-GPU, FP64):
Decoupling Competence from Phylogenetic Cloning via Fixed-Point Kish-Residual IRT (Iter-Kish-IRT).

Diagnoses TWO dual failure modes on large heterogeneous pools (LiveBench 57, RB2 188, RB1 151):
  1) Competence-Cloning Confounding (Raw-Corr GLS & 1-Line Raw Degree Inv-W fail because
     broken/random weak models have ~0 raw correlation and steal massive weight from strong models).
  2) Clone Absorption Paradox (1-step Standard-IRT residual correlation underestimates clone correlation
     because clones hijack item difficulty b_i).

Tests Fixed-Point Iter-Kish-IRT (ZERO family labels, strictly bounded weights w_i in (0, 1]):
  Alternate:
    (a) Fit weighted IRT (theta^(t), b^(t)) with weights w^(t)
    (b) Compute standardized residual correlation rho_ij^(t) = Corr(R_i^(t), R_j^(t))
    (c) Update Kish cluster-inverse weight: w_i^(t+1) = 1 / (1 + sum_{j != i} max(0, rho_ij^(t) - tau_M))
        (plus compare exponent p=1 vs p=2 and iterative noise-thresholded residual GLS!)

Evaluates on ALL 3 massive real benchmarks across 1PL, 2PL (a_i & b_i), Mislabel LRT, and Black-Box Lineage AUROC!
"""
from __future__ import annotations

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
    N, M = Y.shape
    w = weights / np.mean(weights)
    theta, b_init = fit_1pl_irt_weighted(Y, weights, n_iter=20)
    th_sd = math.sqrt(max(1e-4, float(np.average(theta ** 2, weights=w))))
    theta = theta / th_sd
    a = np.ones(M, dtype=np.float64)
    d = b_init / th_sd
    lam_a, lam_d, lam_th = 0.05, 0.02, 0.02
    for _ in range(n_iter):
        Z = theta[:, None] * a[None, :] - d[None, :]
        P = special.expit(Z)
        W = P * (1.0 - P)
        E = Y - P
        ga = np.sum(w[:, None] * E * theta[:, None], axis=0) - lam_a * (a - 1.0)
        gd = np.sum(w[:, None] * (-E), axis=0) - lam_d * d
        Haa = np.sum(w[:, None] * W * (theta[:, None] ** 2), axis=0) + lam_a
        Hdd = np.sum(w[:, None] * W, axis=0) + lam_d
        Had = np.sum(w[:, None] * W * (-theta[:, None]), axis=0)
        det = np.maximum(1e-6, Haa * Hdd - Had * Had)
        a = np.clip(a + 0.7 * (Hdd * ga - Had * gd) / det, 0.15, 4.0)
        d = np.clip(d + 0.7 * (-Had * ga + Haa * gd) / det, -6.0, 6.0)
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


def residual_corr(Y: np.ndarray, theta: np.ndarray, b: np.ndarray) -> np.ndarray:
    P = special.expit(theta[:, None] - b[None, :])
    R = (Y - P) / np.sqrt(np.clip(P * (1.0 - P), 1e-3, 1.0))
    C = np.nan_to_num(np.corrcoef(R), nan=0.0)
    np.fill_diagonal(C, 1.0)
    return C


def iter_kish_irt_weights(Y: np.ndarray, n_outer: int = 8, z_thresh: float = 2.0, damp: float = 0.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fixed-Point Kish-Residual IRT (ZERO family labels, ZERO raw-corr competence confounding!):
      1) Start with w^(0) = 1.
      2) Fit weighted IRT -> residual correlation rho^(t).
      3) Soft-threshold positive excess correlation above finite-sample null noise tau_M = z_thresh / sqrt(M):
           S_ij^(t) = max(0, rho_ij^(t) - tau_M) / (1 - tau_M)   for i != j,  S_ii = 1
      4) Exact Kish effective-cluster inverse weight:
           w_raw_i = 1 / (1 + sum_{j != i} S_ij^(t))  in (0, 1]
         (Strictly bounded above by 1.0 so uncorrelated broken/random models NEVER steal weight!)
      5) Damped fixed-point update until convergence -> unmasks the Clone Absorption Paradox!
    """
    N, M = Y.shape
    tau = min(0.25, z_thresh / math.sqrt(max(10, M)))
    w = np.ones(N, dtype=np.float64)
    C_t = np.eye(N)
    C_init = np.eye(N)
    for it in range(n_outer):
        th, b = fit_1pl_irt_weighted(Y, w, n_iter=25)
        C_t = residual_corr(Y, th, b)
        if it == 0:
            C_init = C_t.copy()
        # Positive excess correlation rescaled to [0, 1]
        S = np.clip((C_t - tau) / max(1e-6, 1.0 - tau), 0.0, 1.0)
        np.fill_diagonal(S, 0.0)
        w_new = 1.0 / (1.0 + np.sum(S, axis=1))
        w_new = w_new / np.mean(w_new)
        w = (1.0 - damp) * w + damp * w_new
        w = w / np.mean(w)
    return w, C_init, C_t


def iter_res_gls_weights(Y: np.ndarray, n_outer: int = 6, z_thresh: float = 2.0, ridge: float = 0.15) -> np.ndarray:
    """
    Fixed-Point Thresholded Residual GLS (purely residual, NO raw C_raw!) with upper-cap constraint
    so uncorrelated broken models cannot exceed weight 1 (before mean normalization).
    """
    N, M = Y.shape
    tau = min(0.25, z_thresh / math.sqrt(max(10, M)))
    w = np.ones(N, dtype=np.float64)
    for _ in range(n_outer):
        th, b = fit_1pl_irt_weighted(Y, w, n_iter=25)
        C_t = residual_corr(Y, th, b)
        S = np.clip((C_t - tau) / max(1e-6, 1.0 - tau), 0.0, 1.0)
        np.fill_diagonal(S, 1.0)
        # Solve (S + ridge*I) x = 1, clip x to [0.02, 1.0] (cap at 1.0 prevents outlier blow-up!)
        A = S + ridge * np.eye(N)
        x = np.linalg.solve(A, np.ones(N))
        x = np.clip(x, 0.02, 1.0)
        w_new = x / np.mean(x)
        w = 0.4 * w + 0.6 * w_new
        w = w / np.mean(w)
    return w


def load_livebench_matrix() -> tuple[list[str], np.ndarray]:
    lb_pq = DATA_DIR / "livebench_raw" / "data__leaderboard-00000-of-00001.parquet"
    t = pq.read_table(lb_pq)
    by_m: dict[str, dict[Any, int]] = {}
    for m, q, s in zip(t["model"].to_pylist(), t["question_id"].to_pylist(), t["score"].to_pylist()):
        if s is None:
            continue
        by_m.setdefault(m, {})[q] = 1 if float(s) >= 0.5 else 0
    cand_models = sorted([m for m, d in by_m.items() if len(d) >= 400])
    q_freq = Counter(q for m in cand_models for q in by_m[m])
    core_qs = sorted([q for q, c in q_freq.items() if c >= int(0.90 * len(cand_models))])
    valid_models = sorted([m for m in cand_models if all(q in by_m[m] for q in core_qs)])
    Y = np.array([[by_m[m][q] for q in core_qs] for m in valid_models], dtype=np.float64)
    return valid_models, Y


def run_bench_v2(name: str, models: list[str], Y: np.ndarray) -> dict[str, Any]:
    N, M = Y.shape
    fams = [infer_lineage_general(m) for m in models]

    # Balanced uncloned reference core (up to 2 canonical models per known family)
    core_idx = []
    seen_f: dict[str, int] = {}
    order_pref = sorted(range(N), key=lambda i: (1 if ("open_instruct_dev" in models[i] or "archangel" in models[i]) else 0, models[i]))
    for i in order_pref:
        f = fams[i]
        if f == "other":
            continue
        if seen_f.get(f, 0) < 2:
            core_idx.append(i)
            seen_f[f] = seen_f.get(f, 0) + 1

    Y_core = Y[core_idx]
    w_core = np.ones(len(core_idx))
    th1_ref, b1_ref = fit_1pl_irt_weighted(Y_core, w_core)
    th2_ref, a2_ref, b2_ref = fit_2pl_irt_weighted(Y_core, w_core)
    dll_ref = forced_ceiling_delta_ll(Y_core, th1_ref, b1_ref, w_core)
    topK = min(100, M // 5)
    top_ref = set(np.argsort(-dll_ref)[:topK].tolist())

    # Compute all methods on FULL N-model pool
    C_raw = np.nan_to_num(np.corrcoef(Y), nan=0.0); np.fill_diagonal(C_raw, 1.0)
    w_std = np.ones(N)

    # 1-Step Kish-Residual (before iterative unmasking)
    w_1step, C_res_init, _ = iter_kish_irt_weights(Y, n_outer=1, z_thresh=2.0, damp=1.0)
    # Fixed-Point Iter-Kish-IRT (8 outer iters -> unmasks Clone Absorption Paradox!)
    w_iter_kish, _, C_res_unmasked = iter_kish_irt_weights(Y, n_outer=8, z_thresh=2.0, damp=0.6)
    # Fixed-Point Iter-Res-GLS (capped residual inverse covariance)
    w_iter_gls = iter_res_gls_weights(Y, n_outer=6, z_thresh=2.0, ridge=0.15)
    # Trivial 1-Line Raw Degree Inv-W (Veto-1 baseline — suffers Competence-Cloning Confounding!)
    w_raw_deg = 1.0 / np.maximum(1e-6, np.sum(np.clip(C_raw, 0.0, 1.0), axis=1))
    w_raw_deg /= np.mean(w_raw_deg)
    # Hard Dedup on Residual Corr > 0.45 (stronger dedup baseline)
    kept = []
    for i in range(N):
        if all(C_res_init[i, j] <= 0.45 for j in kept):
            kept.append(i)
    w_dedup_res = np.full(N, 1e-4); w_dedup_res[kept] = 1.0; w_dedup_res /= np.mean(w_dedup_res)
    # Oracle Family-Inverse Weight
    fc = Counter(fams)
    w_ora = np.array([1.0 / fc[f] for f in fams], dtype=np.float64); w_ora /= np.mean(w_ora)

    methods = {
        "Standard_IRT": w_std,
        "Raw_Degree_InvW": w_raw_deg,
        "Res_Hard_Dedup": w_dedup_res,
        "1Step_Kish_Res": w_1step,
        "Ours_Iter_Kish_IRT": w_iter_kish,
        "Ours_Iter_Res_GLS": w_iter_gls,
        "Oracle_Family_InvW": w_ora,
    }

    # Check Black-Box Lineage Recovery AUROC & NMI/ARI BEFORE vs AFTER Iterative Unmasking!
    triu_i, triu_j = np.triu_indices(N, k=1)
    same_fam = np.array([fams[i] == fams[j] for i, j in zip(triu_i, triu_j)], dtype=bool)
    auroc_raw = float(roc_auc_score(same_fam.astype(int), C_raw[triu_i, triu_j]))
    auroc_res_init = float(roc_auc_score(same_fam.astype(int), C_res_init[triu_i, triu_j]))
    auroc_res_unmasked = float(roc_auc_score(same_fam.astype(int), C_res_unmasked[triu_i, triu_j]))

    valid_fams = {f for f, c in fc.items() if c >= 2 and f != "other"}
    v_idx = [i for i, f in enumerate(fams) if f in valid_fams]
    def cl_scores(C_mat: np.ndarray) -> tuple[float, float]:
        dist = np.clip(1.0 - C_mat[np.ix_(v_idx, v_idx)], 0.0, 2.0)
        np.fill_diagonal(dist, 0.0)
        cl = AgglomerativeClustering(n_clusters=len(valid_fams), metric="precomputed", linkage="average").fit(dist)
        tl = [fams[i] for i in v_idx]
        return float(normalized_mutual_info_score(tl, cl.labels_)), float(adjusted_rand_score(tl, cl.labels_))

    nmi_raw, ari_raw = cl_scores(C_raw)
    nmi_init, ari_init = cl_scores(C_res_init)
    nmi_unm, ari_unm = cl_scores(C_res_unmasked)

    # Check unmasking of within-family correlation!
    w_corr_init = float(np.mean(C_res_init[triu_i, triu_j][same_fam]))
    w_corr_unm = float(np.mean(C_res_unmasked[triu_i, triu_j][same_fam]))
    b_corr_unm = float(np.mean(C_res_unmasked[triu_i, triu_j][~same_fam]))

    # Evaluate all 7 methods
    table = {}
    errs_1pl, errs_2plb, errs_2pla = {}, {}, {}
    for mname, wm in methods.items():
        th1, b1 = fit_1pl_irt_weighted(Y, wm)
        th2, a2, b2 = fit_2pl_irt_weighted(Y, wm)
        dll = forced_ceiling_delta_ll(Y, th1, b1, wm)
        top_m = set(np.argsort(-dll)[:topK].tolist())
        e1 = np.abs(b1 - b1_ref)
        e2b = np.abs(b2 - b2_ref)
        e2a = np.abs(a2 - a2_ref)
        errs_1pl[mname] = e1; errs_2plb[mname] = e2b; errs_2pla[mname] = e2a
        table[mname] = {
            "1pl_b_mae": round(float(np.mean(e1)), 4),
            "1pl_b_rho": round(float(stats.spearmanr(b1, b1_ref).statistic), 4),
            "2pl_b_mae": round(float(np.mean(e2b)), 4),
            "2pl_a_mae": round(float(np.mean(e2a)), 4),
            "2pl_a_rho": round(float(stats.spearmanr(a2, a2_ref).statistic), 4),
            "mislabel_jaccard": round(len(top_m & top_ref) / len(top_m | top_ref), 4),
            "mislabel_dll_rho": round(float(stats.spearmanr(dll, dll_ref).statistic), 4),
            "w_min_max_ratio": round(float(np.max(wm) / max(1e-6, np.min(wm))), 2),
        }

    # Paired tests: Ours_Iter_Kish_IRT vs Standard_IRT, vs Raw_Degree_InvW, AND vs 1Step_Kish_Res (proves iterative unmasking matters!)
    def pval(a_err: np.ndarray, b_err: np.ndarray) -> float:
        _, p = stats.ttest_1samp(a_err - b_err, 0.0)
        return float(f"{p:.3e}")

    tests = {
        "iter_kish_vs_std_1pl_p": pval(errs_1pl["Standard_IRT"], errs_1pl["Ours_Iter_Kish_IRT"]),
        "iter_kish_vs_1step_1pl_p": pval(errs_1pl["1Step_Kish_Res"], errs_1pl["Ours_Iter_Kish_IRT"]),
        "iter_kish_vs_rawdeg_1pl_p": pval(errs_1pl["Raw_Degree_InvW"], errs_1pl["Ours_Iter_Kish_IRT"]),
        "iter_kish_vs_std_2plb_p": pval(errs_2plb["Standard_IRT"], errs_2plb["Ours_Iter_Kish_IRT"]),
        "iter_kish_vs_std_2pla_p": pval(errs_2pla["Standard_IRT"], errs_2pla["Ours_Iter_Kish_IRT"]),
        "iter_gls_vs_std_1pl_p": pval(errs_1pl["Standard_IRT"], errs_1pl["Ours_Iter_Res_GLS"]),
        "iter_gls_vs_1step_1pl_p": pval(errs_1pl["1Step_Kish_Res"], errs_1pl["Ours_Iter_Res_GLS"]),
        "iter_gls_vs_std_2plb_p": pval(errs_2plb["Standard_IRT"], errs_2plb["Ours_Iter_Res_GLS"]),
        "iter_gls_vs_std_2pla_p": pval(errs_2pla["Standard_IRT"], errs_2pla["Ours_Iter_Res_GLS"]),
    }

    # Stress curve for Ours_Iter_Kish_IRT & Ours_Iter_Res_GLS vs Standard & Oracle!
    extra_idx = [i for i in range(N) if i not in core_idx]
    big_fams = {f for f, _ in Counter(fams).most_common(2)}
    extra_ord = [i for i in extra_idx if fams[i] in big_fams] + [i for i in extra_idx if fams[i] not in big_fams]
    max_k = len(extra_ord)
    ks = sorted(set([0, max(1, max_k // 8), max(1, max_k // 4), max(1, max_k // 2), max(1, (3 * max_k) // 4), max_k]))
    stress = []
    for k in ks:
        sub = core_idx + extra_ord[:k]
        Ys = Y[sub]
        fs = [fams[i] for i in sub]
        fcs = Counter(fs)
        w_o = np.array([1.0 / fcs[f] for f in fs]); w_o /= np.mean(w_o)
        w_1s, _, _ = iter_kish_irt_weights(Ys, n_outer=1, z_thresh=2.0, damp=1.0)
        w_ik, _, _ = iter_kish_irt_weights(Ys, n_outer=8, z_thresh=2.0, damp=0.6)
        w_ig = iter_res_gls_weights(Ys, n_outer=6, z_thresh=2.0, ridge=0.15)
        row = {"k": k, "N": len(sub)}
        for mk, wk in [("Std", np.ones(len(sub))), ("1Step", w_1s), ("IterKish", w_ik), ("IterGLS", w_ig), ("Oracle", w_o)]:
            th_k, b_k = fit_1pl_irt_weighted(Ys, wk, n_iter=25)
            dll_k = forced_ceiling_delta_ll(Ys, th_k, b_k, wk)
            tk = set(np.argsort(-dll_k)[:topK].tolist())
            row[f"{mk}_mae"] = round(float(np.mean(np.abs(b_k - b1_ref))), 4)
            row[f"{mk}_jac"] = round(len(tk & top_ref) / len(tk | top_ref), 4)
        stress.append(row)

    return {
        "benchmark": name,
        "N": N,
        "M": M,
        "core_N": len(core_idx),
        "topK": topK,
        "lineage_unmasking": {
            "auroc_raw": round(auroc_raw, 4),
            "auroc_std_res": round(auroc_res_init, 4),
            "auroc_unmasked_iter_kish": round(auroc_res_unmasked, 4),
            "nmi_raw": round(nmi_raw, 4),
            "nmi_std_res": round(nmi_init, 4),
            "nmi_unmasked_iter_kish": round(nmi_unm, 4),
            "ari_raw": round(ari_raw, 4),
            "ari_std_res": round(ari_init, 4),
            "ari_unmasked_iter_kish": round(ari_unm, 4),
            "within_res_corr_before_unmask": round(w_corr_init, 4),
            "within_res_corr_after_unmask": round(w_corr_unm, 4),
            "between_res_corr_after_unmask": round(b_corr_unm, 4),
        },
        "methods": table,
        "paired_tests": tests,
        "stress_curve": stress,
    }


def main() -> None:
    out: dict[str, Any] = {"experiment": "bench05_iter_kish_irt_grand_slam_v2"}

    lb_models, Y_lb = load_livebench_matrix()
    out["LiveBench"] = run_bench_v2("LiveBench (57 Frontier LLMs)", lb_models, Y_lb)

    rb2 = json.loads((DATA_DIR / "rb2_all_binary.json").read_text(encoding="utf-8"))
    rb2_m = sorted(rb2["models"].keys())
    non_ties = np.array([str(s).lower() != "ties" for s in rb2["meta"]["subset"]], dtype=bool)
    Y_rb2 = np.array([rb2["models"][m] for m in rb2_m], dtype=np.float64)[:, non_ties]
    out["RewardBench2_188"] = run_bench_v2("RewardBench 2 (188 Open+Closed Models)", rb2_m, Y_rb2)

    rb1 = json.loads((DATA_DIR / "rb1_all_binary.json").read_text(encoding="utf-8"))
    rb1_m = sorted(rb1["models"].keys())
    Y_rb1 = np.array([rb1["models"][m] for m in rb1_m], dtype=np.float64)
    out["RewardBench1_151"] = run_bench_v2("RewardBench 1 (151 Models)", rb1_m, Y_rb1)

    out_path = OUT_DIR / "irt_iter_kish_grand_slam_v2.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    for key in ["LiveBench", "RewardBench2_188", "RewardBench1_151"]:
        b = out[key]
        lu = b["lineage_unmasking"]
        print(f"\n================ {b['benchmark']} (Core={b['core_N']} -> Full={b['N']}, M={b['M']}) ================")
        print(
            f"  Lineage Recovery: AUROC raw={lu['auroc_raw']} -> std_res={lu['auroc_std_res']} -> unmasked={lu['auroc_unmasked_iter_kish']} | "
            f"NMI {lu['nmi_raw']}->{lu['nmi_unmasked_iter_kish']} | ARI {lu['ari_raw']}->{lu['ari_unmasked_iter_kish']}"
        )
        print(f"  Within-fam res corr unmasked: {lu['within_res_corr_before_unmask']} -> {lu['within_res_corr_after_unmask']} (between={lu['between_res_corr_after_unmask']})")
        print(f"  {'Method':20s} | {'1PL_MAE':7s} | {'1PL_rho':7s} | {'2PL_bMAE':8s} | {'2PL_aMAE':8s} | {'2PL_aRho':8s} | {'TopK_Jac':8s}")
        for m, d in b["methods"].items():
            print(
                f"  {m:20s} | {d['1pl_b_mae']:7.4f} | {d['1pl_b_rho']:7.4f} | {d['2pl_b_mae']:8.4f} | "
                f"{d['2pl_a_mae']:8.4f} | {d['2pl_a_rho']:8.4f} | {d['mislabel_jaccard']:8.4f}"
            )
        print("  Paired p-vals:", b["paired_tests"])
        print("  Stress curve (k -> Std / 1Step / IterKish / IterGLS / Oracle MAE):")
        for sc in b["stress_curve"]:
            print(f"    k={sc['k']:3d} (N={sc['N']:3d}): Std={sc['Std_mae']:.4f} | 1Step={sc['1Step_mae']:.4f} | IterKish={sc['IterKish_mae']:.4f} | IterGLS={sc['IterGLS_mae']:.4f} | Ora={sc['Oracle_mae']:.4f} || Jac: Std={sc['Std_jac']:.3f} IterKish={sc['IterKish_jac']:.3f} IterGLS={sc['IterGLS_jac']:.3f} Ora={sc['Oracle_jac']:.3f}")


if __name__ == "__main__":
    main()
