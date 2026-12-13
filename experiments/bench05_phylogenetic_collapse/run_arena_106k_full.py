#!/usr/bin/env python3
"""
BENCH-05 Track A Full Experiment (0-GPU):
Phylogenetic Over-Decisiveness (Luce Axiom Collapse), Style-Controlled Net Effect,
5-Fold OOF Log-Loss Test, and Cluster-Robust Safe Partial Order on 106,134 Real Chatbot Arena Battles.

Input: experiments/bench05_phylogenetic_collapse/data/arena_100k_compact.csv
Output: experiments/bench05_phylogenetic_collapse/results/arena_106k_full.json
Strictly UTF-8 no-BOM JSON, FP64 precision.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, special, stats

BASE = Path(r"c:\Users\33539\Desktop\auto\auto-research\experiments\bench05_phylogenetic_collapse")
DATA_DIR = BASE / "data"
OUT_DIR = BASE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def infer_arena_lineage(name: str) -> tuple[str, str]:
    """Return (fine_family, lab) from official model name."""
    s = name.lower()
    if "gpt-4o" in s:
        return ("gpt-4o", "openai")
    if "gpt-4" in s:
        return ("gpt-4", "openai")
    if "gpt-3.5" in s:
        return ("gpt-3.5", "openai")
    if "o1-" in s or s == "o1" or "o3-" in s or "chatgpt-4o" in s:
        return ("gpt-4o" if "4o" in s else "o1/o3", "openai")
    if "claude-3-5" in s or "claude-3.5" in s:
        return ("claude-3.5", "anthropic")
    if "claude-3" in s:
        return ("claude-3", "anthropic")
    if "claude-2" in s or "claude-1" in s or "claude-instant" in s:
        return ("claude-1/2", "anthropic")
    if "gemini-1.5" in s or "gemini-exp" in s or "gemini-2" in s:
        return ("gemini-1.5/2", "google")
    if "gemini" in s:
        return ("gemini-1", "google")
    if "gemma-2" in s:
        return ("gemma-2", "google")
    if "gemma" in s:
        return ("gemma-1", "google")
    if "palm" in s:
        return ("palm", "google")
    if "llama-3.1" in s or "llama-3.2" in s or "llama-3.3" in s or "llama-3-" in s or "llama3" in s:
        return ("llama-3", "meta")
    if "llama-2" in s or "codellama" in s:
        return ("llama-2", "meta")
    if "llama" in s:
        return ("llama-1", "meta")
    if "qwen2.5" in s or "qwen-2.5" in s or "qwq" in s:
        return ("qwen-2.5", "alibaba")
    if "qwen2" in s or "qwen-2" in s or "qwen1.5" in s or "qwen-1.5" in s or "qwen" in s:
        return ("qwen-1.5/2", "alibaba")
    if "mistral" in s or "mixtral" in s or "ministral" in s or "codestral" in s or "pixtral" in s:
        return ("mistral", "mistral")
    if "deepseek" in s:
        return ("deepseek", "deepseek")
    if "command-r" in s or "c4ai" in s:
        return ("command-r", "cohere")
    if "yi-" in s:
        return ("yi", "01ai")
    if "glm-" in s or "chatglm" in s:
        return ("glm", "zhipu")
    if "phi-3" in s or "phi-4" in s or "phi-" in s:
        return ("phi", "microsoft")
    if "vicuna" in s:
        return ("vicuna", "lmsys")
    if "nemotron" in s:
        return ("nemotron", "nvidia")
    if "grok" in s:
        return ("grok", "xai")
    if "reka" in s:
        return ("reka", "reka")
    if "jamba" in s:
        return ("jamba", "ai21")
    if "internlm" in s:
        return ("internlm", "shanghai-ai")
    if "athene" in s or "starling" in s:
        return ("nexus/starling", "nexusflow")
    if "wizardlm" in s:
        return ("wizardlm", "wizard")
    if "zephyr" in s:
        return ("zephyr", "hf")
    return (s.split("-")[0], s.split("-")[0])


def fit_bt_mle(a_idx: np.ndarray, b_idx: np.ndarray, y: np.ndarray, n_models: int, l2: float = 1e-4) -> np.ndarray:
    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        diff = theta[a_idx] - theta[b_idx]
        loss = float(np.sum(np.logaddexp(0.0, np.where(y == 1, -diff, diff)))) + 0.5 * l2 * float(np.dot(theta, theta))
        p = special.expit(diff)
        r = p - y
        grad = np.zeros(n_models, dtype=np.float64)
        np.add.at(grad, a_idx, r)
        np.add.at(grad, b_idx, -r)
        grad += l2 * theta
        return loss, grad

    res = optimize.minimize(loss_and_grad, np.zeros(n_models, dtype=np.float64), jac=True, method="L-BFGS-B")
    return res.x - np.mean(res.x)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Fit logistic regression via BFGS and return (coef, se)."""
    d = X.shape[1]

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = X @ w
        loss = float(np.sum(np.logaddexp(0.0, np.where(y == 1, -z, z)))) + 0.5 * l2 * float(np.dot(w, w))
        p = special.expit(z)
        grad = X.T @ (p - y) + l2 * w
        return loss, grad

    res = optimize.minimize(loss_and_grad, np.zeros(d, dtype=np.float64), jac=True, method="BFGS")
    w = res.x
    p = special.expit(X @ w)
    W = p * (1.0 - p)
    H = (X.T * W) @ X + l2 * np.eye(d)
    cov = np.linalg.inv(H)
    se = np.sqrt(np.maximum(1e-12, np.diag(cov)))
    return w, se


def fit_logit_slope(diff: np.ndarray, y: np.ndarray) -> float:
    w, _ = fit_logistic(diff[:, None], y)
    return float(w[0])


def main() -> None:
    path = DATA_DIR / "arena_100k_compact.csv"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            win = r["winner"]
            if win not in ("model_a", "model_b"):
                continue
            y = 1.0 if win == "model_a" else 0.0
            tok_a = float(r["tok_a"] or 0.0)
            tok_b = float(r["tok_b"] or 0.0)
            bold_a = float(r["bold_a"] or 0.0)
            bold_b = float(r["bold_b"] or 0.0)
            hdr_a = float(r["hdr_a"] or 0.0)
            hdr_b = float(r["hdr_b"] or 0.0)
            is_code = str(r["is_code"]).lower() == "true"
            is_math = str(r["is_math"]).lower() == "true"
            rows.append((r["model_a"], r["model_b"], y, tok_a, tok_b, bold_a, bold_b, hdr_a, hdr_b, is_code, is_math))

    models = sorted({m for r in rows for m in (r[0], r[1])})
    m2i = {m: i for i, m in enumerate(models)}
    fams = [infer_arena_lineage(m)[0] for m in models]
    labs = [infer_arena_lineage(m)[1] for m in models]

    n_b = len(rows)
    a_idx = np.array([m2i[r[0]] for r in rows], dtype=np.int64)
    b_idx = np.array([m2i[r[1]] for r in rows], dtype=np.int64)
    y = np.array([r[2] for r in rows], dtype=np.float64)
    tok_a = np.array([r[3] for r in rows], dtype=np.float64)
    tok_b = np.array([r[4] for r in rows], dtype=np.float64)
    bold_a = np.array([r[5] for r in rows], dtype=np.float64)
    bold_b = np.array([r[6] for r in rows], dtype=np.float64)
    hdr_a = np.array([r[7] for r in rows], dtype=np.float64)
    hdr_b = np.array([r[8] for r in rows], dtype=np.float64)
    is_code = np.array([r[9] for r in rows], dtype=bool)
    is_math = np.array([r[10] for r in rows], dtype=bool)

    same_fam = np.array([fams[i] == fams[j] for i, j in zip(a_idx, b_idx)], dtype=bool)
    same_lab = np.array([labs[i] == labs[j] for i, j in zip(a_idx, b_idx)], dtype=bool)
    same_lab_only = same_lab & (~same_fam)
    cross_lab = ~same_lab

    # Style features: signed differences + absolute style similarity (to rebut "it's just formatting similarity"!)
    d_logtok = np.log1p(tok_a) - np.log1p(tok_b)
    d_bold = np.log1p(bold_a) - np.log1p(bold_b)
    d_hdr = np.log1p(hdr_a) - np.log1p(hdr_b)
    style_dist = np.abs(d_logtok) + 0.5 * np.abs(d_bold) + 0.5 * np.abs(d_hdr)
    style_sim = np.exp(-style_dist)  # in (0, 1], 1 = identical length/markdown formatting

    # 5-fold strict out-of-sample CV for BT scores
    rng = np.random.default_rng(20261213)
    perm = rng.permutation(n_b)
    folds = np.array_split(perm, 5)
    oof_diff = np.zeros(n_b, dtype=np.float64)
    for k in range(5):
        val_ix = folds[k]
        tr_mask = np.ones(n_b, dtype=bool)
        tr_mask[val_ix] = False
        th_k = fit_bt_mle(a_idx[tr_mask], b_idx[tr_mask], y[tr_mask], len(models))
        oof_diff[val_ix] = th_k[a_idx[val_ix]] - th_k[b_idx[val_ix]]

    # 1. Unadjusted 3-tier OOF slopes & Bootstrap 95% CI
    beta_cross = fit_logit_slope(oof_diff[cross_lab], y[cross_lab])
    beta_fam = fit_logit_slope(oof_diff[same_fam], y[same_fam])
    beta_lab_all = fit_logit_slope(oof_diff[same_lab], y[same_lab])
    beta_lab_only = fit_logit_slope(oof_diff[same_lab_only], y[same_lab_only])

    kappa_fam = beta_fam / beta_cross
    kappa_lab = beta_lab_all / beta_cross
    kappa_lab_only = beta_lab_only / beta_cross

    n_boot = 1000
    kf_b, kl_b, klo_b = np.zeros(n_boot), np.zeros(n_boot), np.zeros(n_boot)
    ix_c = np.where(cross_lab)[0]
    ix_f = np.where(same_fam)[0]
    ix_l = np.where(same_lab)[0]
    ix_lo = np.where(same_lab_only)[0]
    for b in range(n_boot):
        bc = fit_logit_slope(oof_diff[rng.choice(ix_c, len(ix_c), True)], y[rng.choice(ix_c, len(ix_c), True)])  # fix: paired index!
    # Clean paired index bootstrap
    for b in range(n_boot):
        sc = rng.choice(ix_c, len(ix_c), True)
        sf = rng.choice(ix_f, len(ix_f), True)
        sl = rng.choice(ix_l, len(ix_l), True)
        slo = rng.choice(ix_lo, len(ix_lo), True)
        bc = fit_logit_slope(oof_diff[sc], y[sc])
        kf_b[b] = fit_logit_slope(oof_diff[sf], y[sf]) / bc
        kl_b[b] = fit_logit_slope(oof_diff[sl], y[sl]) / bc
        klo_b[b] = fit_logit_slope(oof_diff[slo], y[slo]) / bc

    # 2. Style-Controlled Joint Logistic Model (rebuts "pure length/formatting similarity"!)
    # logit P(A > B) = b0 * diff + b_fam * (diff * same_fam) + b_labonly * (diff * same_lab_only)
    #                  + b_sim * (diff * style_sim) + g1 * d_logtok + g2 * d_bold + g3 * d_hdr
    X_ctrl = np.column_stack(
        [
            oof_diff,
            oof_diff * same_fam.astype(np.float64),
            oof_diff * same_lab_only.astype(np.float64),
            oof_diff * style_sim,
            d_logtok,
            d_bold,
            d_hdr,
        ]
    )
    w_ctrl, se_ctrl = fit_logistic(X_ctrl, y)
    z_ctrl = w_ctrl / se_ctrl
    p_ctrl = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_ctrl)))
    ctrl_names = ["diff_base", "diff_x_same_family", "diff_x_same_lab_only", "diff_x_style_sim", "d_logtok", "d_bold", "d_hdr"]

    # Also test WITHOUT style_sim interaction (controlling direct style covariates only)
    X_ctrl_direct = np.column_stack([oof_diff, oof_diff * same_fam.astype(np.float64), oof_diff * same_lab_only.astype(np.float64), d_logtok, d_bold, d_hdr])
    w_cd, se_cd = fit_logistic(X_ctrl_direct, y)
    z_cd = w_cd / se_cd
    p_cd = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_cd)))

    # 3. Strict 5-fold Nested CV Log-Loss & Brier comparison: Standard 1D BT vs Phylogenetic-BT
    nll_bt = np.zeros(n_b)
    nll_ph = np.zeros(n_b)
    brier_bt = np.zeros(n_b)
    brier_ph = np.zeros(n_b)
    for k in range(5):
        val_ix = folds[k]
        tr_ix = np.concatenate([folds[j] for j in range(5) if j != k])
        bc_tr = fit_logit_slope(oof_diff[tr_ix][cross_lab[tr_ix]], y[tr_ix][cross_lab[tr_ix]])
        bf_tr = fit_logit_slope(oof_diff[tr_ix][same_fam[tr_ix]], y[tr_ix][same_fam[tr_ix]])
        blo_tr = fit_logit_slope(oof_diff[tr_ix][same_lab_only[tr_ix]], y[tr_ix][same_lab_only[tr_ix]])
        dv, yv = oof_diff[val_ix], y[val_ix]
        s_ph = np.where(same_fam[val_ix], bf_tr, np.where(same_lab_only[val_ix], blo_tr, bc_tr))
        z_bt = bc_tr * dv
        z_ph = s_ph * dv
        nll_bt[val_ix] = np.logaddexp(0.0, np.where(yv == 1, -z_bt, z_bt))
        nll_ph[val_ix] = np.logaddexp(0.0, np.where(yv == 1, -z_ph, z_ph))
        brier_bt[val_ix] = (special.expit(z_bt) - yv) ** 2
        brier_ph[val_ix] = (special.expit(z_ph) - yv) ** 2

    d_nll_fam = nll_bt[same_fam] - nll_ph[same_fam]
    d_nll_lab = nll_bt[same_lab] - nll_ph[same_lab]
    d_nll_all = nll_bt - nll_ph
    _, p_nll_fam = stats.ttest_1samp(d_nll_fam, 0.0)
    _, p_nll_lab = stats.ttest_1samp(d_nll_lab, 0.0)
    _, p_nll_all = stats.ttest_1samp(d_nll_all, 0.0)

    # 4. Domain stratification: Code vs Math vs General
    domain_stats = {}
    for dname, dmask in [("Code", is_code), ("Math", is_math), ("Non-Code/Non-Math", (~is_code) & (~is_math))]:
        mc = dmask & cross_lab
        ml = dmask & same_lab
        mf = dmask & same_fam
        bc_d = fit_logit_slope(oof_diff[mc], y[mc])
        bl_d = fit_logit_slope(oof_diff[ml], y[ml])
        bf_d = fit_logit_slope(oof_diff[mf], y[mf]) if np.sum(mf) > 30 else float("nan")
        domain_stats[dname] = {
            "n_cross": int(np.sum(mc)),
            "n_same_lab": int(np.sum(ml)),
            "n_same_fam": int(np.sum(mf)),
            "kappa_same_lab": round(bl_d / bc_d, 4),
            "kappa_same_fam": round(bf_d / bc_d, 4) if not math.isnan(bf_d) else None,
        }

    # 5. Top-20 Adversarial Drop Robustness vs Resolution Trade-off (Cluster-Robust Safe Partial Order)
    th_full = fit_bt_mle(a_idx, b_idx, y, len(models))
    order = np.argsort(-th_full)
    top20 = order[:20]

    diff_full = th_full[a_idx] - th_full[b_idx]
    p_full = special.expit(diff_full)
    w_full = p_full * (1.0 - p_full)
    H = np.zeros((len(models), len(models)), dtype=np.float64)
    np.add.at(H, (a_idx, a_idx), w_full)
    np.add.at(H, (b_idx, b_idx), w_full)
    np.add.at(H, (a_idx, b_idx), -w_full)
    np.add.at(H, (b_idx, a_idx), -w_full)
    H += 1e-4 * np.eye(len(models))
    cov_std = np.linalg.inv(H)

    # Compute influence-based minimum drop to flip EACH pair among Top-20 (190 pairs!)
    n_pairs20 = 20 * 19 // 2
    pair_records = []
    for ii in range(20):
        for jj in range(ii + 1, 20):
            mi, mj = int(top20[ii]), int(top20[jj])
            gap = float(th_full[mi] - th_full[mj])
            se_std = math.sqrt(max(1e-12, cov_std[mi, mi] + cov_std[mj, mj] - 2 * cov_std[mi, mj]))
            is_kin = (fams[mi] == fams[mj]) or (labs[mi] == labs[mj])
            mult = kappa_fam if fams[mi] == fams[mj] else (kappa_lab_only if labs[mi] == labs[mj] else 1.0)
            se_clu = se_std * max(1.0, mult)

            # Exact first-order worst-case battle drop fraction needed to flip (mi, mj)
            v_vec = np.zeros(len(models))
            v_vec[mi] = 1.0
            v_vec[mj] = -1.0
            h_inv_v = np.linalg.solve(H, v_vec)
            infl = (p_full - y) * (h_inv_v[a_idx] - h_inv_v[b_idx])
            neg_sorted = np.sort(infl)
            cum_d = np.cumsum(neg_sorted)
            min_drop = int(np.searchsorted(-cum_d, gap) + 1)
            pair_records.append(
                {
                    "rank_i": ii + 1,
                    "rank_j": jj + 1,
                    "model_i": models[mi],
                    "model_j": models[mj],
                    "same_lab": labs[mi] == labs[mj],
                    "same_fam": fams[mi] == fams[mj],
                    "gap": gap,
                    "z_std": gap / se_std,
                    "z_clu": gap / se_clu,
                    "min_drop_battles": min_drop,
                    "min_drop_pct": 100.0 * min_drop / n_b,
                }
            )

    # Verify exact refit flip for Top-1 vs Top-2
    r12 = pair_records[0]
    m1, m2 = int(top20[0]), int(top20[1])
    v12 = np.zeros(len(models)); v12[m1] = 1.0; v12[m2] = -1.0
    h12 = np.linalg.solve(H, v12)
    infl12 = (p_full - y) * (h12[a_idx] - h12[b_idx])
    drop_ix = np.argsort(infl12)[: r12["min_drop_battles"]]
    km = np.ones(n_b, dtype=bool); km[drop_ix] = False
    th_refit = fit_bt_mle(a_idx[km], b_idx[km], y[km], len(models))
    flip12_verified = bool(th_refit[m1] < th_refit[m2])

    # Pareto curve: Resolution Rate vs Adversarial Drop Flips across alpha / drop budgets!
    eps_grid_pct = [0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
    z_holm = float(stats.norm.ppf(1.0 - 0.05 / (2.0 * n_pairs20)))  # Bonferroni over 190 pairs
    pareto_rows = []
    for eps in eps_grid_pct:
        # Total order commits all 190 pairs
        flips_total = sum(1 for r in pair_records if r["min_drop_pct"] <= eps)
        # Standard Wald (z > 1.96)
        w196 = [r for r in pair_records if r["z_std"] > 1.96]
        flips_w196 = sum(1 for r in w196 if r["min_drop_pct"] <= eps)
        # Standard FWER Safe Partial Order (z_std > z_holm)
        std_po = [r for r in pair_records if r["z_std"] > z_holm]
        flips_std_po = sum(1 for r in std_po if r["min_drop_pct"] <= eps)
        # Cluster-Robust Safe Partial Order (z_clu > z_holm AND drop-certified > eps_target=0.05%)
        clu_po = [r for r in pair_records if r["z_clu"] > z_holm]
        flips_clu_po = sum(1 for r in clu_po if r["min_drop_pct"] <= eps)
        # Drop-Certified Cluster Partial Order (eps_cert = 0.05%)
        cert_po = [r for r in pair_records if r["z_clu"] > z_holm and r["min_drop_pct"] > 0.05]
        flips_cert_po = sum(1 for r in cert_po if r["min_drop_pct"] <= eps)
        pareto_rows.append(
            {
                "drop_budget_pct": eps,
                "total_order_flips_of_190": flips_total,
                "wald95_resolved": len(w196),
                "wald95_flips": flips_w196,
                "fwer_std_po_resolved": len(std_po),
                "fwer_std_po_flips": flips_std_po,
                "fwer_clu_po_resolved": len(clu_po),
                "fwer_clu_po_flips": flips_clu_po,
                "cert005_clu_po_resolved": len(cert_po),
                "cert005_clu_po_flips": flips_cert_po,
            }
        )

    out = {
        "experiment": "bench05_trackA_arena_106k_full",
        "n_decisive_battles": n_b,
        "n_models": len(models),
        "n_same_family_battles": int(np.sum(same_fam)),
        "n_same_lab_battles": int(np.sum(same_lab)),
        "n_same_lab_diff_fam_battles": int(np.sum(same_lab_only)),
        "n_cross_lab_battles": int(np.sum(cross_lab)),
        "oof_slopes": {
            "beta_cross_lab": round(beta_cross, 5),
            "beta_same_family": round(beta_fam, 5),
            "beta_same_lab_all": round(beta_lab_all, 5),
            "beta_same_lab_diff_fam": round(beta_lab_only, 5),
            "kappa_same_family": round(kappa_fam, 4),
            "kappa_same_family_ci95": [round(float(np.quantile(kf_b, 0.025)), 4), round(float(np.quantile(kf_b, 0.975)), 4)],
            "kappa_same_family_p": round(float(2.0 * min(np.mean(kf_b <= 1.0), np.mean(kf_b >= 1.0))), 6),
            "implied_rho_same_family": round(1.0 - 1.0 / (kappa_fam ** 2), 4) if kappa_fam > 1.0 else 0.0,
            "kappa_same_lab_all": round(kappa_lab, 4),
            "kappa_same_lab_all_ci95": [round(float(np.quantile(kl_b, 0.025)), 4), round(float(np.quantile(kl_b, 0.975)), 4)],
            "kappa_same_lab_all_p": round(float(2.0 * min(np.mean(kl_b <= 1.0), np.mean(kl_b >= 1.0))), 6),
            "kappa_same_lab_diff_fam": round(kappa_lab_only, 4),
            "kappa_same_lab_diff_fam_ci95": [round(float(np.quantile(klo_b, 0.025)), 4), round(float(np.quantile(klo_b, 0.975)), 4)],
        },
        "style_controlled_regression": {
            ctrl_names[i]: {"coef": round(float(w_ctrl[i]), 5), "se": round(float(se_ctrl[i]), 5), "z": round(float(z_ctrl[i]), 3), "p": float(f"{p_ctrl[i]:.3e}")}
            for i in range(len(ctrl_names))
        },
        "style_direct_controlled_regression": {
            ["diff_base", "diff_x_same_family", "diff_x_same_lab_only", "d_logtok", "d_bold", "d_hdr"][i]: {
                "coef": round(float(w_cd[i]), 5), "z": round(float(z_cd[i]), 3), "p": float(f"{p_cd[i]:.3e}")
            }
            for i in range(6)
        },
        "cv_nll_comparison": {
            "same_family_nll_gain": round(float(np.mean(d_nll_fam)), 6),
            "same_family_p": float(f"{p_nll_fam:.3e}"),
            "same_lab_nll_gain": round(float(np.mean(d_nll_lab)), 6),
            "same_lab_p": float(f"{p_nll_lab:.3e}"),
            "overall_nll_gain": round(float(np.mean(d_nll_all)), 6),
            "overall_p": float(f"{p_nll_all:.3e}"),
        },
        "domain_stratification": domain_stats,
        "top20_models": [models[int(i)] for i in top20],
        "top1_vs_top2_flip": {
            "top1": r12["model_i"],
            "top2": r12["model_j"],
            "same_lab": r12["same_lab"],
            "same_fam": r12["same_fam"],
            "min_drop_battles": r12["min_drop_battles"],
            "min_drop_pct": round(r12["min_drop_pct"], 5),
            "exact_refit_verified": flip12_verified,
        },
        "top20_pareto_robustness": pareto_rows,
    }
    out_path = OUT_DIR / "arena_106k_full.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ ARENA 106K FULL: 3-TIER OOF OVER-DECISIVENESS ================")
    print(f"Decisive battles: {n_b} | Models: {len(models)} | SameFam: {out['n_same_family_battles']} | SameLab: {out['n_same_lab_battles']} | CrossLab: {out['n_cross_lab_battles']}")
    for k, v in out["oof_slopes"].items():
        print(f"  {k:32s}: {v}")
    print("\n--- Style-Controlled Logistic Regression (controlling length + bold + headers + style_sim) ---")
    for k, v in out["style_controlled_regression"].items():
        print(f"  {k:24s}: coef={v['coef']:+.5f}, z={v['z']:+6.2f}, p={v['p']}")
    print("\n--- 5-Fold Nested CV NLL Gain (Phylogenetic-BT vs Standard 1D BT) ---")
    for k, v in out["cv_nll_comparison"].items():
        print(f"  {k:24s}: {v}")
    print("\n--- Domain Stratification ---")
    for k, v in domain_stats.items():
        print(f"  {k:20s}: {v}")
    print("\n--- Top-1 vs Top-2 Flip ---")
    print(" ", out["top1_vs_top2_flip"])
    print("\n--- Top-20 Resolution vs Adversarial Drop Flips ---")
    for row in pareto_rows:
        print(" ", row)


if __name__ == "__main__":
    main()
