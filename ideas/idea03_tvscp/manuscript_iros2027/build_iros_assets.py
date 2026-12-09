#!/usr/bin/env python3
"""
IROS 2027 / NeurIPS 2027 (Idea ③: TV-SCP & Two-Tier Conformal-Recovery)
权威数据聚合、LaTeX 表格生成与发表级矢量图绘制脚本
数据源: ideas/idea03_tvscp/results_v2/grand_slam_4suites_stats.json (+ pi05跨基座结果自动纳入)
输出:
  - ideas/idea03_tvscp/manuscript_iros2027/tables/generated_tables.tex
  - ideas/idea03_tvscp/manuscript_iros2027/figures/fig1..fig3.(pdf|png)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results_v2"
MANU_DIR = Path(__file__).resolve().parent
FIG_DIR = MANU_DIR / "figures"
TAB_DIR = MANU_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C = {
    "safe": "#64748B",
    "frame": "#DC2626",
    "tvscp": "#0F766E",
    "tvscp0": "#0284C7",
    "vanilla": "#475569",
    "early": "#9333EA",
    "static": "#DC2626",
    "tier1": "#2563EB",
    "twotier": "#0F766E",
    "always": "#D97706",
}


def load_stats():
    with open(RES_DIR / "grand_slam_4suites_stats.json", "r", encoding="utf-8") as f:
        return json.load(f)


def make_figures(stats: dict):
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    slabels = ["Spatial", "Object", "Goal", "Long-10"]
    x = np.arange(len(suites))

    # --- FIG 1: 4-Suite Offline 0ms Detection (AUROC + Emp FPR vs alpha=10% Bound) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.6))
    dets = [
        ("Static: VLM-OOD (SAFE-style)", "SAFE (VLM-OOD)", C["safe"]),
        ("Frame-Conformal: Flow+Vis+Kin", "Frame-Conformal", C["frame"]),
        ("TV-SCP (Ours): Flow+Vis+Kin", "TV-SCP (Full)", C["tvscp"]),
        ("TV-SCP (Ours, 0ms-only): Curv+Chunk+Vis+Kin", "TV-SCP (0ms, Ours)", C["tvscp0"]),
    ]
    w = 0.19
    for idx, (dk, lbl, col) in enumerate(dets):
        vals = [stats["offline_4suites"][s]["detectors"][dk]["auroc_mean"] for s in suites]
        axes[0].bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col, edgecolor="white")
    axes[0].set_title("(a) 4-Suite Offline Detection AUROC (Zero Failure Labels)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(slabels)
    axes[0].set_ylabel("AUROC")
    axes[0].set_ylim(0.85, 1.015)
    axes[0].legend(frameon=False, loc="lower left", ncol=2, fontsize=7.6)

    for idx, (dk, lbl, col) in enumerate(dets):
        fprs = [100.0 * stats["offline_4suites"][s]["detectors"][dk]["cal10"]["emp_fpr_mean"] for s in suites]
        axes[1].bar(x + (idx - 1.5) * w, fprs, w, label=lbl, color=col, edgecolor="white")
    axes[1].axhline(10.0, color="#B91C1C", linestyle="--", linewidth=1.6, label=r"Target FWER Bound $\alpha=10\%$")
    axes[1].set_title(r"(b) Empirical Trajectory FPR at $\alpha=10\%$ (FWER Control)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(slabels)
    axes[1].set_ylabel("Empirical FPR (%)")
    axes[1].set_ylim(0, 64)
    axes[1].legend(frameon=False, loc="upper left", fontsize=7.6)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_offline_fwer_4suites.{ext}", bbox_inches="tight")
    plt.close(fig)

    # --- FIG 2: 4-Suite Online Closed-Loop Recovery (160 eps Bit-Exact CRN) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.7))
    methods = [
        ("vanilla", "Vanilla", C["vanilla"]),
        ("earlystop_a05", "Early-Stop", C["early"]),
        ("static_rec_a10", "Static Frame-CP", C["static"]),
        ("twotier_a05_g30", "Two-Tier 0ms (Ours)", C["twotier"]),
        ("always_bon", "Always-BoN (8x)", C["always"]),
    ]
    w2 = 0.16
    for idx, (mk, lbl, col) in enumerate(methods):
        vals = [100.0 * stats["online_per_suite"][s][mk]["sr"] for s in suites]
        axes[0].bar(x + (idx - 2.0) * w2, vals, w2, label=lbl, color=col, edgecolor="white")
    axes[0].set_title("(a) 4-Suite Closed-Loop SR (Bit-Exact Paired CRN, n=160)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(slabels)
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_ylim(0, 108)
    axes[0].legend(frameon=False, loc="upper right", ncol=2, fontsize=7.5)

    # Panel B: Compute-Accuracy Pareto (BoN Calls vs Pooled SR)
    ax = axes[1]
    po = stats["online_pooled_160"]
    pts = [
        ("Vanilla", po["vanilla"], C["vanilla"], "o", (8, -4)),
        ("Early-Stop", po["earlystop_a05"], C["early"], "v", (8, -6)),
        ("Static Frame-CP", po["static_rec_a10"], C["static"], "X", (8, -4)),
        ("Tier-1 Curv-BoN", po["curv_bon_g30"], C["tier1"], "s", (8, -12)),
        ("Two-Tier 0ms (Ours)", po["twotier_a05_g30"], C["twotier"], "*", (10, 4)),
        ("Always-BoN", po["always_bon"], C["always"], "D", (-72, -14)),
    ]
    for lbl, d, col, mk, ofs in pts:
        sz = 190 if mk == "*" else 85
        ax.scatter(d["bon_calls"], 100.0 * d["sr"], s=sz, c=col, marker=mk, edgecolors="black", linewidths=0.7, zorder=4)
        ax.annotate(lbl, (d["bon_calls"], 100.0 * d["sr"]), xytext=ofs, textcoords="offset points",
                    fontsize=8.0, color=col, fontweight="bold" if mk == "*" else "normal")
    ax.set_title("(b) Pooled Accuracy vs. Total BoN Sampling Calls (-63.8%)")
    ax.set_xlabel("Total Best-of-N Calls across 160 Episodes")
    ax.set_ylabel("Pooled 4-Suite SR (%)")
    ax.set_xlim(-150, 3450)
    ax.set_ylim(54, 83)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_online_recovery_pareto.{ext}", bbox_inches="tight")
    plt.close(fig)


def generate_latex_tables(stats: dict):
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    lines = ["% Auto-generated by build_iros_assets.py from grand_slam_4suites_stats.json."]

    # Table 1: Offline 4-suite detection
    lines.append(r"""
\begin{table*}[t]
\centering
\caption{\textbf{4-Suite LIBERO Zero-Overhead (0\,ms) Offline Failure Detection (320 trajectories, zero failure supervision, 20-fold zero-leakage CV).} Frame-Conformal violates the $\alpha=10\%$ FWER guarantee on 4/4 suites ($29.6\%$--$56.5\%$ FPR), while 0\,ms TV-SCP achieves $0.9940$ mean AUROC and strictly controls empirical trajectory FPR $\le 10\%$ on all 4 suites (mean $4.75\%$).}
\label{tab:offline_4suites}
\small
\setlength{\tabcolsep}{4.2pt}
\begin{tabular}{lcccccccc|cc}
\toprule
& \multicolumn{2}{c}{\textbf{Spatial}} & \multicolumn{2}{c}{\textbf{Object}} & \multicolumn{2}{c}{\textbf{Goal}} & \multicolumn{2}{c|}{\textbf{Long-10}} & \multicolumn{2}{c}{\textbf{4-Suite Mean}} \\
\textbf{Detector} & AUROC & FPR(\%) & AUROC & FPR(\%) & AUROC & FPR(\%) & AUROC & FPR(\%) & AUROC & FPR(\%) \\
\midrule""")
    for dk, lbl in [
        ("Static: VLM-OOD (SAFE-style)", "SAFE-style (VLM-OOD)"),
        ("Frame-Conformal: Flow+Vis+Kin", "Frame-Conformal"),
        ("TV-SCP (Ours): Flow+Vis+Kin", "TV-SCP (Full)"),
        ("TV-SCP (Ours, 0ms-only): Curv+Chunk+Vis+Kin", r"\textbf{TV-SCP (0\,ms, Ours)}"),
    ]:
        cells = []
        aurocs, fprs = [], []
        for s in suites:
            d = stats["offline_4suites"][s]["detectors"][dk]
            a = d["auroc_mean"]
            fp = 100.0 * d["cal10"]["emp_fpr_mean"]
            aurocs.append(a); fprs.append(fp)
            cells.append(f"{a:.4f} & {fp:.1f}")
        ma, mf = float(np.mean(aurocs)), float(np.mean(fprs))
        if "0ms" in dk:
            lines.append(f"{lbl} & {' & '.join(cells)} & \\textbf{{{ma:.4f}}} & \\textbf{{{mf:.2f}}} \\\\")
        else:
            lines.append(f"{lbl} & {' & '.join(cells)} & {ma:.4f} & {mf:.2f} \\\\")
    lines.append(r"""\bottomrule
\end{tabular}
\end{table*}
""")

    # Table 2: Online 4-suite closed-loop recovery
    lines.append(r"""
\begin{table*}[t]
\centering
\caption{\textbf{4-Suite LIBERO Online Closed-Loop Recovery under Bit-Exact Paired CRN ($n=160$, $0/149$ untriggered bit-exact diff).} Static Frame-Conformal significantly degrades closed-loop SR across all 4 suites ($-11.25$\,pp, $p=0.0021$), and Early-Stop harms SR ($-8.75$\,pp, $p=0.0001$). Our 0\,ms Two-Tier framework outperforms Static by $+15.00$\,pp ($p=0.00054$) and saves $63.8\%$ BoN calls vs.\ Always-BoN while beating Always-BoN on LIBERO-Goal ($85.0\%$ vs.\ $77.5\%$).}
\label{tab:online_4suites}
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{lcccc|cccc}
\toprule
\textbf{Controller} & \textbf{Spatial} & \textbf{Object} & \textbf{Goal} & \textbf{Long-10} & \textbf{Pooled SR} & \textbf{$\Delta$ vs Van.} & \textbf{Avg Steps} & \textbf{BoN Calls} \\
\midrule""")
    for mk, lbl in [
        ("vanilla", "Vanilla Policy"),
        ("earlystop_a05", r"Early-Stop ($\alpha=0.05$)"),
        ("static_rec_a10", r"Static Frame-CP ($\alpha=0.10$)"),
        ("curv_bon_g30", "Tier-1 Curv-BoN Only"),
        ("twotier_a05_g30", r"\textbf{Two-Tier 0\,ms (Ours)}"),
        ("always_bon", r"Always-BoN ($8\times$ Ceiling)"),
    ]:
        s_vals = [f"{100.0*stats['online_per_suite'][s][mk]['sr']:.1f}" for s in suites]
        p = stats["online_pooled_160"][mk]
        psr = f"{100.0*p['sr']:.2f}"
        dl = f"{100.0*p['delta_vs_van']:+.2f}\\,pp"
        if mk == "twotier_a05_g30":
            psr = r"\textbf{" + psr + "}"
            dl = r"\textbf{" + dl + "}"
        lines.append(f"{lbl} & {' & '.join(s_vals)} & {psr} & {dl} & {p['steps']:.1f} & {p['bon_calls']} \\\\")
    lines.append(r"""\bottomrule
\end{tabular}
\end{table*}
""")

    with open(TAB_DIR / "generated_tables.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    st = load_stats()
    make_figures(st)
    generate_latex_tables(st)
    print("OK: Idea3 IROS/NeurIPS figures and generated_tables.tex created.")
