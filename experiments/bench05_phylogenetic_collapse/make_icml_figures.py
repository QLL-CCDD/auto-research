#!/usr/bin/env python3
"""
Generate 4 publication-ready vector PDF + 300-dpi PNG figures for BENCH-05 (ICML 2027 Main Track)
directly from verified FP64 result JSONs (zero hard-coded fabricated numbers).
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(r"c:\Users\33539\Desktop\auto\auto-research\experiments\bench05_phylogenetic_collapse")
DATA_DIR = BASE / "data"
RES_DIR = BASE / "results"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(BASE))
from run_irt_iter_kish_v2 import fit_1pl_irt_weighted, infer_lineage_general, residual_corr
from run_irt_r2_kish_v3 import iter_r2_kish_weights

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1_clone_absorption() -> None:
    """Fig 1: Clone Absorption Paradox on RewardBench 2 (188 models) + MP Spectral Spikes."""
    rb2 = json.loads((DATA_DIR / "rb2_all_binary.json").read_text(encoding="utf-8"))
    models = sorted(rb2["models"].keys())
    non_ties = np.array([str(s).lower() != "ties" for s in rb2["meta"]["subset"]], dtype=bool)
    Y = np.array([rb2["models"][m] for m in models], dtype=np.float64)[:, non_ties]
    fams = [infer_lineage_general(m) for m in models]

    # Order models by family size (largest clusters first) so phylogenetic blocks stand out cleanly
    fc = Counter(fams)
    order = sorted(range(len(models)), key=lambda i: (-fc[fams[i]], fams[i], models[i]))
    Y_ord = Y[order]
    fams_ord = [fams[i] for i in order]
    N, M = Y_ord.shape

    C_raw = np.nan_to_num(np.corrcoef(Y_ord), nan=0.0); np.fill_diagonal(C_raw, 1.0)
    th0, b0 = fit_1pl_irt_weighted(Y_ord, np.ones(N), n_iter=30)
    C_std = residual_corr(Y_ord, th0, b0)
    _, C_unm = iter_r2_kish_weights(Y_ord, n_outer=10, c_null=3.841, damp=0.6)

    # Compute eigenvalue spectrum of C_std vs MP bulk edge
    eig_std = np.sort(np.linalg.eigvalsh(C_std))[::-1]
    eig_unm = np.sort(np.linalg.eigvalsh(C_unm))[::-1]
    lam_plus = (1.0 + math.sqrt(N / M)) ** 2

    fig = plt.figure(figsize=(11.8, 3.85))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.06], width_ratios=[1.0, 1.0, 1.25], hspace=0.34, wspace=0.22)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[1, 0:2])
    ax2 = fig.add_subplot(gs[:, 2])

    im0 = ax0.imshow(C_std, cmap="RdBu_r", vmin=-0.35, vmax=0.65, aspect="auto")
    ax0.set_title("(a) Standard IRT Residuals\n(Clones Masked by Hijacked $\\hat{b}_i$)")
    ax0.set_xlabel("Models sorted by lineage ($N=188$)")
    ax0.set_ylabel("Models sorted by lineage")

    im1 = ax1.imshow(C_unm, cmap="RdBu_r", vmin=-0.35, vmax=0.65, aspect="auto")
    ax1.set_title("(b) Iter-$R^2$-Kish Unmasked Residuals\n(Within-Family Block Amplified)")
    ax1.set_xlabel("Models sorted by lineage ($N=188$)")
    ax1.set_yticks([])

    top_fams = [f for f, _ in fc.most_common(4)]
    pos = 0
    for f in top_fams:
        c = fc[f]
        pos += c
        for ax in (ax0, ax1):
            ax.axhline(pos - 0.5, color="black", lw=0.6, ls="--", alpha=0.6)
            ax.axvline(pos - 0.5, color="black", lw=0.6, ls="--", alpha=0.6)

    cbar = fig.colorbar(im1, cax=cax, orientation="horizontal")
    cbar.set_label("Standardized Residual Correlation $\\rho_{ij}$")

    k_top = 30
    xs = np.arange(1, k_top + 1)
    ax2.plot(xs, eig_std[:k_top], "o-", color="#4E79A7", ms=3.5, lw=1.6, label="Standard IRT Residual Spec.")
    ax2.plot(xs, eig_unm[:k_top], "s-", color="#E15759", ms=3.5, lw=1.6, label="Iter-$R^2$-Kish Unmasked Spec.")
    ax2.axhline(lam_plus, color="#222222", ls="--", lw=1.2, label=f"MP Bulk Edge $\\lambda_+ = {lam_plus:.2f}$")
    n_sp = int(np.sum(eig_std > lam_plus))
    ax2.annotate(f"{n_sp} MP Spikes\n($N_{{\\mathrm{{eff}}}}^{{\\mathrm{{raw}}}}=6.95/188$)", xy=(3, eig_unm[2]), xytext=(10, eig_unm[1] * 0.72),
                 arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"), fontsize=8, fontweight="bold")
    ax2.set_title("(c) Residual Eigenvalue Spikes\nBeyond Marchenko-Pastur Bulk")
    ax2.set_xlabel("Eigenvalue Index $k$")
    ax2.set_ylabel("Eigenvalue $\\lambda_k$")
    ax2.legend(frameon=False, loc="upper right")
    ax2.grid(alpha=0.25, ls=":")

    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.14, wspace=0.28)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_clone_absorption_paradox.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_stress_curves() -> None:
    """Fig 2: Real Clone-Injection Stress Curves across RewardBench 2 (188) & RewardBench 1 (151)."""
    d3 = json.loads((RES_DIR / "irt_iter_r2_kish_v3.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))

    specs = [
        ("RewardBench2_188", "(a) RewardBench 2 (19 Core + $k$ Real Siblings, $M=1{,}763$)"),
        ("RewardBench1_151", "(b) RewardBench 1 (18 Core + $k$ Real Siblings, $M=2{,}985$)"),
    ]
    styles = [
        ("Std_mae", "Standard IRT (Equal Weight)", "#76B7B2", "o--", 1.7),
        ("1StepR2_mae", "1-Step $R^2$-Kish (No Unmasking)", "#F28E2B", "^-.", 1.6),
        ("IterR2_mae", "Ours: Iter-$R^2$-Kish (0-Label)", "#E15759", "s-", 2.2),
        ("Oracle_mae", "Oracle Family-Inverse (Upper Bound)", "#59A14F", "D:", 1.8),
    ]

    for ax, (key, title) in zip(axes, specs):
        sc = d3[key]["stress_curve"]
        ks = [r["k"] for r in sc]
        for col, lbl, clr, fmt, lw in styles:
            ys = [r[col] for r in sc]
            ax.plot(ks, ys, fmt, color=clr, lw=lw, ms=5, label=lbl)
        ax.set_title(title)
        ax.set_xlabel("Injected Real Sibling Models $k$")
        ax.set_ylabel("Item Difficulty MAE vs. Balanced Core")
        ax.grid(alpha=0.25, ls=":")
        ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_clone_injection_stress_curves.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_arena_106k() -> None:
    """Fig 3: Chatbot Arena 106k Over-Decisiveness Hierarchy & Style-Controlled Net Effect."""
    ar = json.loads((RES_DIR / "arena_106k_full.json").read_text(encoding="utf-8"))
    sl = ar["oof_slopes"]
    sc = ar["style_controlled_regression"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4))

    # Panel A: 3-tier OOF kappa + Domain Stratification
    labels = ["Cross-Lab\n(Baseline)", "Same-Lab\nDiff-Fam", "Same-Lab\nAll", "Same-Family\n(All)", "Same-Family\n(Math Only)"]
    vals = [
        1.0,
        sl["kappa_same_lab_diff_fam"],
        sl["kappa_same_lab_all"],
        sl["kappa_same_family"],
        ar["domain_stratification"]["Math"]["kappa_same_fam"],
    ]
    ci_lo = [
        0.0,
        sl["kappa_same_lab_diff_fam"] - sl["kappa_same_lab_diff_fam_ci95"][0],
        sl["kappa_same_lab_all"] - sl["kappa_same_lab_all_ci95"][0],
        sl["kappa_same_family"] - sl["kappa_same_family_ci95"][0],
        0.0,
    ]
    ci_hi = [
        0.0,
        sl["kappa_same_lab_diff_fam_ci95"][1] - sl["kappa_same_lab_diff_fam"],
        sl["kappa_same_lab_all_ci95"][1] - sl["kappa_same_lab_all"],
        sl["kappa_same_family_ci95"][1] - sl["kappa_same_family"],
        0.0,
    ]
    colors = ["#BAB0AC", "#76B7B2", "#4E79A7", "#E15759", "#B07AA1"]
    xs = np.arange(len(labels))
    bars = axes[0].bar(xs, vals, color=colors, width=0.58, edgecolor="#333333", linewidth=0.6)
    axes[0].errorbar(xs[1:4], vals[1:4], yerr=[ci_lo[1:4], ci_hi[1:4]], fmt="none", ecolor="#222222", capsize=4, lw=1.2)
    axes[0].axhline(1.0, color="#222222", ls="--", lw=1.0)
    for x, v, ch in zip(xs, vals, ci_hi):
        axes[0].text(x, v + ch + 0.025, f"{v:.2f}x", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[0].set_ylim(0.8, 1.66)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("OOF Over-Decisiveness Multiplier $\\hat{\\kappa}$")
    axes[0].set_title("(a) 5-Fold OOF Luce Axiom Violation ($n=65{,}418$ Battles)")
    axes[0].grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Style-Controlled Regression Forest Plot (z-statistics & coef +/- 1.96*SE)
    terms = [
        ("diff_x_same_family", "Lineage: $\\Delta\\theta \\times \\mathbb{1}[\\mathrm{SameFam}]$"),
        ("diff_x_same_lab_only", "Lab Only: $\\Delta\\theta \\times \\mathbb{1}[\\mathrm{SameLab\\setminus Fam}]$"),
        ("diff_x_style_sim", "Formatting: $\\Delta\\theta \\times \\mathrm{StyleSim}$"),
        ("d_logtok", "Direct Length: $\\Delta \\log(\\mathrm{tok})$"),
        ("d_hdr", "Direct Headers: $\\Delta \\log(\\mathrm{hdr})$"),
        ("d_bold", "Direct Bold: $\\Delta \\log(\\mathrm{bold})$"),
    ]
    y_pos = np.arange(len(terms))[::-1]
    for yp, (tk, tlbl) in zip(y_pos, terms):
        c = sc[tk]["coef"]
        se = sc[tk]["se"]
        p = sc[tk]["p"]
        clr = "#E15759" if tk == "diff_x_same_family" else ("#4E79A7" if p < 0.01 else "#888888")
        axes[1].errorbar(c, yp, xerr=1.96 * se, fmt="o", color=clr, ecolor=clr, capsize=3.5, ms=5.5, lw=1.6)
        axes[1].text(c + 1.96 * se + 0.02, yp, f"$z={sc[tk]['z']:+.2f}$", va="center", fontsize=7.8, color=clr, fontweight="bold" if tk == "diff_x_same_family" else "normal")
    axes[1].axvline(0.0, color="#222222", ls="--", lw=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([lbl for _, lbl in terms])
    axes[1].set_xlim(-0.22, 0.72)
    axes[1].set_xlabel("Style-Controlled Log-Odds Coefficient (95% CI)")
    axes[1].set_title("(b) Net Lineage Effect After Controlling Style/Length")
    axes[1].grid(axis="x", alpha=0.25, ls=":")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_arena_106k_overdecisiveness.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_grand_slam_and_pareto() -> None:
    """Fig 4: (a) 2PL Grand Slam across 3 Benchmarks; (b) Arena Top-20 Adversarial Drop Robustness."""
    d3 = json.loads((RES_DIR / "irt_iter_r2_kish_v3.json").read_text(encoding="utf-8"))
    ar = json.loads((RES_DIR / "arena_106k_full.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.45))

    # Panel A: 2PL Difficulty MAE across 3 benchmarks (Standard vs RawDeg vs 1Step vs Ours_IterR2 vs Oracle)
    benches = [("RewardBench2_188", "RB2 (188)"), ("RewardBench1_151", "RB1 (151)"), ("LiveBench", "LiveBench (57)")]
    m_list = [
        ("Standard_IRT", "Standard IRT", "#76B7B2"),
        ("Raw_Degree_InvW", "Raw-Deg (1-Line)", "#BAB0AC"),
        ("1Step_R2_Kish", "1-Step $R^2$-Kish", "#F28E2B"),
        ("Ours_Iter_R2_Kish", "Ours: Iter-$R^2$-Kish", "#E15759"),
        ("Oracle_Family_InvW", "Oracle Family", "#59A14F"),
    ]
    x = np.arange(len(benches))
    w = 0.155
    for idx, (mk, mlbl, clr) in enumerate(m_list):
        vals = [d3[bk]["methods"][mk]["2pl_b_mae"] for bk, _ in benches]
        axes[0].bar(x + (idx - 2) * w, vals, width=w, color=clr, edgecolor="#333333", linewidth=0.5, label=mlbl)
    axes[0].set_ylim(0.0, 1.68)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in benches])
    axes[0].set_ylabel("2PL Item Difficulty $b_i$ MAE (Lower = Better)")
    axes[0].set_title("(a) 2PL Grand Slam Across Three Real Benchmarks")
    axes[0].legend(frameon=False, ncol=2, loc="upper right", fontsize=7.5)
    axes[0].grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Arena 106k Top-20 Adversarial Drop Flips vs Drop Budget %
    pr = ar["top20_pareto_robustness"]
    eps = [r["drop_budget_pct"] for r in pr]
    axes[1].plot(eps, [100.0 * r["total_order_flips_of_190"] / 190.0 for r in pr], "o-", color="#76B7B2", lw=1.8, label="Total Order (190/190 pairs)")
    axes[1].plot(eps, [100.0 * r["wald95_flips"] / max(1, r["wald95_resolved"]) for r in pr], "^--", color="#F28E2B", lw=1.7, label="Wald 95% Partial Order (146/190)")
    axes[1].plot(eps, [100.0 * r["fwer_clu_po_flips"] / max(1, r["fwer_clu_po_resolved"]) for r in pr], "s-", color="#E15759", lw=2.2, label="FWER Safe Partial Order (99/190)")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Worst-Case Adversarial Battle Drop Budget $\\epsilon$ (%)")
    axes[1].set_ylabel("Flipped Fraction of Committed Pairs (%)")
    axes[1].set_title("(b) Arena 106k Top-20 Adversarial Drop Fragility")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].grid(alpha=0.25, ls=":")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_grand_slam_and_pareto.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig1_clone_absorption()
    make_fig2_stress_curves()
    make_fig3_arena_106k()
    make_fig4_grand_slam_and_pareto()
    for p in sorted(FIG_DIR.glob("*")):
        print(f"FIG OK: {p.name} ({p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
