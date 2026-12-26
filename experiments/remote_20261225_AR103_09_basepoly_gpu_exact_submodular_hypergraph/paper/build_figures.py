#!/usr/bin/env python3
"""Generate publication-grade vector figures for BasePoly-GPU directly from locked JSON/CSV artifacts.

All numeric values are read verbatim from `../results/fig_data/*.{csv,json}` and frozen
`../results/*.json` (zero hard-coded experimental numbers). Every figure is verified for
G41-2 zero legend occlusion via `tier1_harness.check_matplotlib_legend_occlusion(fig)`.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
EXP_DIR = PAPER_DIR.parent
RES_DIR = EXP_DIR / "results"
FIG_DATA_DIR = RES_DIR / "fig_data"
OUT_DIR = PAPER_DIR / "figures"
REPO_ROOT = EXP_DIR.parent.parent

if (REPO_ROOT / "experiments" / "common").is_dir():
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "common"))
import tier1_harness  # noqa: E402

# Unified ICML palette (colorblind-safe, high contrast in print & screen)
C_BLUE = "#2E54A1"
C_LBLUE = "#4874CB"
C_CYAN = "#0093C9"
C_RED = "#C83136"
C_GREEN = "#4C9A52"
C_AMBER = "#E59400"
C_PURPLE = "#7A4EA3"
C_GREY = "#6B7280"
C_LGREY = "#E5E7EB"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def save_and_verify(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    occ = tier1_harness.check_matplotlib_legend_occlusion(fig)
    assert occ["g41_zero_occlusion_ok"], f"G41-2 legend occlusion failed on {stem}: {occ}"
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=200)
    plt.close(fig)
    print(f"[OK] Saved {pdf_p.name} & {png_p.name} (G41-2 occlusion={occ['occluded_points']})")


def build_fig1_kernel_and_hardware() -> None:
    """Fig. 1: (a) 5-tier Merge-Hull CUDA kernel speedup vs length-bucketed torchisotonic;
    (b) RTX 4090 vs A100-SXM4 & FP32-WS->FP64 exact certification wall time (4 large graphs)."""
    f1 = json.loads((FIG_DATA_DIR / "fig1_kernel_throughput_exactness.json").read_text(encoding="utf-8"))
    f3 = json.loads((FIG_DATA_DIR / "fig3_a100_vs_4090_fp32ws_and_dsfm300s.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 2.38), gridspec_kw={"width_ratios": [1.02, 1.06]})
    fig.subplots_adjust(wspace=0.32)

    # --- Panel (a): Kernel Throughput Speedup vs Length-Bucketed torchisotonic ---
    rows = f1["throughput_vs_lb_torchisotonic"]
    label_map = {
        "Ragged_PowerLaw_100k_k2_2000": "Ragged-100k\n($k_{\\max}{=}2\\mathrm{k}$)",
        "Real_trivago_clicks_233k": "trivago\n(727k nnz)",
        "Real_congress_bills_full_127k": "congress\n(2.29M nnz)",
        "Real_coauth_DBLP_full": "DBLP\n(9.58M nnz)",
    }
    x = np.arange(len(rows)) * 1.08
    w = 0.195
    sp_p1_64 = [r["speedup_p1_f64"] for r in rows]
    sp_p1_32 = [r["speedup_p1_f32_exact"] for r in rows]
    sp_p2_ss = [r["speedup_p2_ss"] for r in rows]
    sp_p2_ms = [r["speedup_p2_ms"] for r in rows]

    b1 = ax1.bar(x - 1.5 * w, sp_p1_64, width=w, color=C_BLUE, label="FP64 $p{=}1$ PAVA")
    b2 = ax1.bar(x - 0.5 * w, sp_p1_32, width=w, color=C_CYAN, label="FP32 $p{=}1$ PAVA")
    b3 = ax1.bar(x + 0.5 * w, sp_p2_ss, width=w, color=C_GREEN, label="FP64 $p{=}2$ (vs. single-sort)")
    b4 = ax1.bar(x + 1.5 * w, sp_p2_ms, width=w, color=C_AMBER, label="FP64 $p{=}2$ (vs. multi-sort)")

    ax1.axhline(1.0, color=C_GREY, linestyle="--", linewidth=0.8, zorder=0)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.18,
                f"{h:.1f}x",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=5.6,
                color="#1F2937",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([label_map[r["workload"]] for r in rows], fontsize=6.6)
    ax1.set_ylabel("Speedup vs. bucketed torchisotonic ($\\times$)", fontsize=7.4)
    ax1.set_ylim(0, 13.4)
    ax1.set_title("(a) 5-Tier Merge-Hull Kernel Speedup (4090)", fontsize=7.9, pad=5)
    ax1.grid(axis="y", linestyle=":", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True,
               facecolor="white", framealpha=0.95, edgecolor="#D1D5DB", fontsize=5.9,
               handlelength=1.1, columnspacing=0.8)

    # --- Panel (b): Hardware Scaling & WS32->FP64 Exact Polish (p=2 Unweighted) ---
    hw_rows = [r for r in f3["hardware_comparison_rows"] if r["workload"] == "TrueQDSFM_p2_Unweighted"]
    order = ["coauth-MAG-Geology", "congress-bills-full", "coauth-DBLP-full", "amazon-reviews-full"]
    by_ds = {r["dataset"]: r for r in hw_rows}
    ds_labels = {
        "coauth-MAG-Geology": "MAG-Geol\n(3.87M nnz)",
        "congress-bills-full": "congress\n(2.29M nnz)",
        "coauth-DBLP-full": "DBLP\n(9.58M nnz)",
        "amazon-reviews-full": "amazon-rev\n(73.1M nnz)",
    }
    x2 = np.arange(len(order)) * 1.08
    w2 = 0.195
    t_4090_64 = [by_ds[d]["rtx4090_pure_f64_s"] for d in order]
    t_4090_ws = [by_ds[d]["rtx4090_ws32_f64_s"] for d in order]
    t_a100_64 = [by_ds[d]["a100_pure_f64_s"] for d in order]
    t_a100_ws = [by_ds[d]["a100_ws32_f64_s"] for d in order]

    c1 = ax2.bar(x2 - 1.5 * w2, t_4090_64, width=w2, color=C_RED, alpha=0.88, label="4090 Pure FP64")
    c2 = ax2.bar(x2 - 0.5 * w2, t_4090_ws, width=w2, color=C_AMBER, label="4090 WS32$\\rightarrow$FP64")
    c3 = ax2.bar(x2 + 0.5 * w2, t_a100_64, width=w2, color=C_LBLUE, label="A100* Pure FP64")
    c4 = ax2.bar(x2 + 1.5 * w2, t_a100_ws, width=w2, color=C_BLUE, label="A100* WS32$\\rightarrow$FP64")

    ax2.set_yscale("log")
    ax2.set_ylim(0.24, 950.0)
    for bars in (c1, c2, c3, c4):
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.1f}" if h >= 10 else f"{h:.2f}"
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.15,
                lbl,
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=5.6,
                color="#1F2937",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([ds_labels[d] for d in order], fontsize=6.6)
    ax2.set_ylabel("Exact FP64 Wall Time (rel. gap $\\leq 10^{-6}$, s)", fontsize=7.4)
    ax2.set_title("(b) 4090 vs. A100* & WS32$\\rightarrow$FP64 ($p{=}2$ Unw.)", fontsize=7.9, pad=5)
    ax2.grid(axis="y", linestyle=":", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95,
               edgecolor="#D1D5DB", fontsize=5.9, handlelength=1.1, columnspacing=0.7)

    save_and_verify(fig, "fig1_kernel_and_hardware")


def build_fig2_phase_diagram() -> None:
    """Fig. 2: Zero-omission 8-graph x 7-arm x 3-workload equal-kernel 5-seed phase diagram."""
    with (FIG_DATA_DIR / "fig2_7graph_5seed_phase_diagram.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    datasets = [
        ("walmart-trips", "walmart (1106)"),
        ("trivago-clicks", "trivago (81)"),
        ("tags-ask-ubuntu", "tags (87)"),
        ("congress-bills-full", "congress (6.7)"),
        ("coauth-DBLP-full", "DBLP (268)"),
        ("coauth-MAG-Geology", "MAG-Geol (314)"),
        ("Guardrail_G1_NearRegular", "Guardrail G1 (2.0)"),
        ("amazon-reviews-full", "amazon (898)"),
    ]
    arms = [
        ("Inc_rHPDHG_a0.0", "Inc-rHPDHG"),
        ("OverRelaxed_ADMM_1.5_Fused", "Fused ADMM"),
        ("PC11_PlainPDHG_sig1", "PC11 ($\\sigma_0{=}1$)"),
        ("PC11_PlainPDHG_sig10", "PC11 ($\\sigma_0{=}10$)"),
        ("Veto1A_Unprecond_rHPDHG", "Unprec. rHPDHG"),
        ("Dual_BT_FISTA_OC", "Dual FISTA"),
        ("Dual_BB_SPG_GLL", "Dual BB-SPG"),
    ]
    workloads = [
        ("TrueQDSFM_p2_Unweighted", "(a) True QDSFM ($p{=}2, W{=}I$)"),
        ("TrueQDSFM_p2_DegWeighted_PageRank", "(b) PageRank ($p{=}2, W{=}D$)"),
        ("Proximal_DSFM_p1_TV", "(c) $\\ell_1$-TV / Prox-DSFM ($p{=}1$)"),
    ]

    lookup = {(r["dataset"], r["workload"], r["solver"]): r for r in rows}

    # Custom clean green-yellow-orange-red colormap for slowdown ratio log2(t / t_best)
    cmap = LinearSegmentedColormap.from_list(
        "phase_cmap", ["#1B7837", "#74C476", "#FEE08B", "#F46D43", "#B2182B"]
    )
    norm = Normalize(vmin=0.0, vmax=2.6)  # log2(1x) = 0 to log2(6x+) = 2.6

    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.90), sharey=True)
    fig.subplots_adjust(wspace=0.09, right=0.915)

    for wi, (wkey, wtitle) in enumerate(workloads):
        ax = axes[wi]
        ax.set_xlim(-0.5, len(arms) - 0.5)
        ax.set_ylim(len(datasets) - 0.5, -0.5)

        for di, (dkey, _) in enumerate(datasets):
            # Best wall time among fully converged (5/5), else highest n_conv >= 4
            cands = []
            for akey, _ in arms:
                r = lookup.get((dkey, wkey, akey))
                if r and int(r["n_conv"]) == 5:
                    cands.append(float(r["wall_mean_s"]))
            if not cands:
                for akey, _ in arms:
                    r = lookup.get((dkey, wkey, akey))
                    if r and int(r["n_conv"]) >= 4:
                        cands.append(float(r["wall_mean_s"]))
            best_t = min(cands) if cands else 1.0

            for ai, (akey, _) in enumerate(arms):
                r = lookup.get((dkey, wkey, akey))
                if r is None:
                    # Omitted non-contender on amazon 5-seed (verified DNF on seed 101)
                    rect = mpatches.Rectangle((ai - 0.5, di - 0.5), 1, 1, facecolor="#F3F4F6", edgecolor="white", linewidth=0.7)
                    ax.add_patch(rect)
                    ax.text(ai, di, "--", ha="center", va="center", fontsize=6.5, color="#9CA3AF")
                    continue

                n_conv = int(r["n_conv"])
                t_val = float(r["wall_mean_s"])
                if n_conv == 0:
                    rect = mpatches.Rectangle((ai - 0.5, di - 0.5), 1, 1, facecolor="#E5E7EB", edgecolor="white", linewidth=0.7, hatch="///", alpha=0.9)
                    ax.add_patch(rect)
                    ax.text(ai, di, "DNF\n0/5", ha="center", va="center", fontsize=5.5, color="#4B5563", fontweight="bold")
                elif n_conv < 4:
                    # Low partial convergence (1/5..3/5): neutral light grey + subtle hatch (distinct from speed colorbar)
                    rect = mpatches.Rectangle((ai - 0.5, di - 0.5), 1, 1, facecolor="#ECEEF1", edgecolor="white", linewidth=0.7, hatch="///", alpha=0.92)
                    ax.add_patch(rect)
                    t_str = f"{t_val:.1f}s" if t_val >= 10 else f"{t_val:.2f}s"
                    ax.text(ai, di, f"{t_str}\n({n_conv}/5)", ha="center", va="center", fontsize=5.3, color="#374151")
                elif n_conv == 4:
                    # 4/5 convergence (e.g. amazon PageRank or trivago ADMM): speed color + matched light/dark text contrast
                    ratio = max(1.0, t_val / best_t)
                    val = math.log2(ratio)
                    col = cmap(norm(min(2.6, val)))
                    is_best = abs(t_val - best_t) <= 1e-6
                    rect = mpatches.Rectangle(
                        (ai - 0.5, di - 0.5), 1, 1, facecolor=col,
                        edgecolor="#111827" if is_best else "white",
                        linewidth=1.1 if is_best else 0.7,
                        linestyle="--" if is_best else "-",
                        alpha=0.88, zorder=3 if is_best else 1,
                    )
                    ax.add_patch(rect)
                    t_str = f"{t_val:.1f}s" if t_val >= 10 else f"{t_val:.2f}s"
                    txt_col = "white" if (val < 0.35 or val > 1.75) else "#111827"
                    ax.text(ai, di, f"{t_str}\n(4/5)", ha="center", va="center", fontsize=5.3, color=txt_col,
                            fontweight="bold" if is_best else "normal", zorder=4)
                else:
                    ratio = max(1.0, t_val / best_t)
                    val = math.log2(ratio)
                    col = cmap(norm(min(2.6, val)))
                    is_best = abs(t_val - best_t) <= 1e-9
                    rect = mpatches.Rectangle(
                        (ai - 0.5, di - 0.5), 1, 1,
                        facecolor=col,
                        edgecolor="#111827" if is_best else "white",
                        linewidth=1.2 if is_best else 0.7,
                        zorder=3 if is_best else 1,
                    )
                    ax.add_patch(rect)
                    t_str = f"{t_val:.1f}" if t_val >= 10 else (f"{t_val:.3f}" if t_val < 0.1 else f"{t_val:.2f}")
                    txt_col = "white" if (val < 0.35 or val > 1.75) else "#111827"
                    ax.text(ai, di, f"{t_str}s", ha="center", va="center", fontsize=5.7,
                            color=txt_col, fontweight="bold" if is_best else "normal", zorder=4)

        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([lbl for _, lbl in arms], fontsize=5.8, rotation=38, ha="right", rotation_mode="anchor")
        ax.set_title(wtitle, fontsize=7.5, pad=6)
        ax.tick_params(axis="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)

    axes[0].set_yticks(range(len(datasets)))
    axes[0].set_yticklabels([lbl for _, lbl in datasets], fontsize=6.8)
    axes[0].set_ylabel("Hypergraph ($d_{\\max}/\\bar{d}$ skew)", fontsize=7.6)

    # Colorbar on far right
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.928, 0.22, 0.015, 0.63])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0.0, 1.0, 2.0, 2.6])
    cb.set_ticklabels(["1x", "2x", "4x", "$\\geq$6x"])
    cb.set_label("Slowdown vs. row best", fontsize=6.8)
    cb.ax.tick_params(labelsize=6.5)

    save_and_verify(fig, "fig2_phase_diagram")


def build_fig3_cpu_vbk_dsfm() -> None:
    """Fig. 3: (a) Fair 32T Xeon CPU vs GPU attribution decomposition;
    (b) VBK+Dinic O(sum k_r^2) edge blowup vs BasePoly-GPU O(nnz);
    (c) 73.1M-nnz amazon-reviews Discrete DSFM trajectories on 4090 Xeon vs A100 ModelArts."""
    f4 = json.loads((FIG_DATA_DIR / "fig4_cpu_multicore_and_vbk_cliff.json").read_text(encoding="utf-8"))
    f3 = json.loads((FIG_DATA_DIR / "fig3_a100_vs_4090_fp32ws_and_dsfm300s.json").read_text(encoding="utf-8"))
    p1m = json.loads((RES_DIR / "part1_main.json").read_text(encoding="utf-8"))
    t2_4 = json.loads((RES_DIR / "tier2_4090_confirm.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.35, 2.38), gridspec_kw={"width_ratios": [1.38, 0.94, 1.00]})
    fig.subplots_adjust(wspace=0.38)

    # --- Panel (a): CPU vs GPU Speedup Attribution Decomposition (12 workloads) ---
    c_rows = f4["cpu_vs_gpu_rows"]
    short_ds = {
        "walmart-trips": "walmart",
        "trivago-clicks": "trivago",
        "tags-ask-ubuntu": "tags",
        "congress-bills-full": "congress",
        "coauth-DBLP-full": "DBLP",
        "coauth-MAG-Geology": "MAG-Geol",
    }
    labels = []
    hw_sp = []
    best_sp = []
    cross_sp = []
    for r in c_rows:
        wtag = "p2" if "p2" in r["workload"] else "p1"
        labels.append(f"{short_ds[r['dataset']]} ({wtag})")
        hw = r["cpu_32t_s"] / r["gpu_inc0_s"]
        best_gpu = min(r["gpu_inc0_s"], r["gpu_fused_admm_s"])
        best_cpu = r["cpu_32t_s"] if r["cpu_1t_s"] is None else min(r["cpu_32t_s"], r["cpu_1t_s"])
        hw_sp.append(hw)
        best_sp.append(best_cpu / best_gpu)
        cross_sp.append(r["cpu_32t_s"] / best_gpu)

    y = np.arange(len(labels))
    h = 0.36
    ax1.barh(y - h / 2, hw_sp, height=h, color=C_BLUE, label="Same-alg HW (vs. 32T)")
    ax1.barh(y + h / 2, best_sp, height=h, color=C_GREEN, label="Best GPU vs. Best CPU")
    # Mark tags p=1 cross-algorithm speedup dynamically from frozen JSON (zero hard-coding)
    tags_p1_idx = labels.index("tags (p1)")
    ax1.scatter([cross_sp[tags_p1_idx]], [tags_p1_idx + h / 2], marker="D", s=22,
                facecolor="white", edgecolor=C_RED, linewidth=1.1, zorder=5,
                label=f"Cross-alg (tags p1: {cross_sp[tags_p1_idx]:.1f}x)")

    ax1.set_xscale("log")
    ax1.set_xlim(5.0, 320.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=6.2)
    ax1.set_ylim(len(labels) - 0.35, -3.55)
    ax1.set_xlabel("Exact Speedup (rel. gap $\\leq 10^{-6}$, $\\times$)", fontsize=7.1)
    ax1.set_title("(a) 32T CPU vs. 4090 Attribution", fontsize=7.5, pad=5)
    ax1.grid(axis="x", linestyle=":", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), ncol=1, frameon=True,
               facecolor="white", framealpha=0.96, edgecolor="#D1D5DB", fontsize=5.1,
               handlelength=1.1, borderpad=0.30, labelspacing=0.20)

    # --- Panel (b): VBK+Dinic Edge Blowup Cliff vs BasePoly-GPU O(nnz) ---
    vbk_tab = p1m["part1e_amazon_reviews_and_vbk_cliff"]["vbk_crossover_table"]
    b2_ds = t2_4["section_b2_7graphs_5seeds"]["datasets"]
    vbk_names = ["walmart", "trivago", "congress", "amazon"]
    vbk_keys = ["walmart-trips", "trivago-clicks", "congress-bills-full", "amazon-reviews"]
    b2_keys = ["walmart-trips", "trivago-clicks", "congress-bills-full", "amazon-reviews-full"]

    nnz_vals = [b2_ds[k]["stats"]["nnz"] for k in b2_keys]
    vbk_edges = [vbk_tab[k]["sqrt_sym_strictly_concave"]["vbk_dinic"]["n_directed_edges"] for k in vbk_keys]
    oom_flags = [vbk_tab[k]["sqrt_sym_strictly_concave"]["vbk_dinic"]["oom_cliff"] for k in vbk_keys]

    xv = np.arange(len(vbk_names))
    wv = 0.34
    ax2.bar(xv - wv / 2, nnz_vals, width=wv, color=C_BLUE, label="BasePoly-GPU ($\\mathrm{nnz}$)")
    bar_cols = [C_RED if oom else C_AMBER for oom in oom_flags]
    vbk_bars = ax2.bar(xv + wv / 2, vbk_edges, width=wv, color=bar_cols, label="VBK+Dinic ($\\sqrt{j(k{-}j)}$)")
    for bi, (bar, oom) in enumerate(zip(vbk_bars, oom_flags)):
        if oom:
            bar.set_hatch("///")
            ax2.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() * 1.25, "OOM",
                     ha="center", va="bottom", fontsize=5.8, color=C_RED, fontweight="bold")

    ax2.set_yscale("log")
    ax2.set_ylim(2e5, 4e11)
    ax2.set_xticks(xv)
    ax2.set_xticklabels(vbk_names, fontsize=6.5, rotation=18)
    ax2.set_ylabel("Incidences / Directed Edges", fontsize=7.2)
    ax2.set_title("(b) VBK $O(\\sum k_r^2)$ Cliff vs. $O(\\mathrm{nnz})$", fontsize=7.6, pad=5)
    ax2.grid(axis="y", linestyle=":", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#D1D5DB", fontsize=5.7, handlelength=1.1)

    # --- Panel (c): Full 73.1M-nnz amazon-reviews Discrete DSFM Convergence (4090 vs A100 host) ---
    h4090 = f3["amazon_reviews_discrete_dsfm_90s_4090"]["history"]
    ha100 = f3["amazon_reviews_discrete_dsfm_300s_a100"]["history"]

    t4 = [h["time_s"] for h in h4090]
    g4 = [100.0 * h["rel_gap"] for h in h4090]
    ta = [h["time_s"] for h in ha100]
    ga = [100.0 * h["rel_gap"] for h in ha100]

    gap4_pct = 100.0 * float(f3["amazon_reviews_discrete_dsfm_90s_4090"]["rel_disc_gap"])
    gapa_pct = 100.0 * float(f3["amazon_reviews_discrete_dsfm_300s_a100"]["rel_disc_gap"])
    ax3.plot(t4, g4, "-o", color=C_BLUE, markersize=3.0, linewidth=1.35, label="4090 + Xeon host (850 it)")
    ax3.plot(ta, ga, "--s", color=C_RED, markersize=3.0, linewidth=1.35, label="A100* + slower host (500 it)")
    ax3.annotate(
        f"{gap4_pct:.3f}%", xy=(t4[-1], g4[-1]), xytext=(t4[-1] + 22, g4[-1] * 1.15),
        fontsize=6.2, color=C_BLUE, fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_BLUE, "lw": 0.7},
    )
    ax3.annotate(
        f"{gapa_pct:.3f}%\n(CPU cert)", xy=(ta[-1], ga[-1]), xytext=(ta[-1] - 118, ga[-1] * 2.15),
        fontsize=5.8, color=C_RED,
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 0.7},
    )
    ax3.set_yscale("log")
    ax3.set_ylim(1.0, 420.0)
    ax3.set_xlim(0, 325)
    ax3.set_xlabel("Wall-Clock Time (s)", fontsize=7.1)
    ax3.set_ylabel("Relative Discrete Gap (%)", fontsize=7.1)
    ax3.set_title("(c) 73.1M-nnz Discrete DSFM", fontsize=7.5, pad=5)
    ax3.grid(True, linestyle=":", zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95,
               edgecolor="#D1D5DB", fontsize=5.3, handlelength=1.3)

    save_and_verify(fig, "fig3_cpu_vbk_dsfm")


def build_fig4_clustering_boundaries() -> None:
    """Fig. 4: Extended 11-point symmetric lambda-grid local clustering & honest negative boundaries."""
    f5 = json.loads((FIG_DATA_DIR / "fig5_extended_lambda_clustering_boundaries.json").read_text(encoding="utf-8"))
    lams = f5["lam_grid"]
    grows = f5["grid_rows"]

    def get_curve(ds: str, meth: str, col: str) -> list[float]:
        by_l = {float(r["lambda"]): r[col] for r in grows if r["dataset"] == ds and r["method"] == meth}
        return [float(by_l[float(l)]) for l in lams]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.35, 2.18))
    fig.subplots_adjust(wspace=0.36)

    # --- Panel (a): trivago-clicks Conductance (phi_AON & phi_sub) ---
    ax1.plot(lams, get_curve("trivago-clicks", "BasePoly_p2_sqrt_sym", "mean_phi_aon"),
             "-o", color=C_BLUE, markersize=3.0, lw=1.3, label="BasePoly $\\phi_{\\mathrm{AON}}$")
    ax1.plot(lams, get_curve("trivago-clicks", "CliqueExpansion_CG", "mean_phi_aon"),
             "--o", color=C_RED, markersize=2.8, lw=1.2, label="CliqueExp $\\phi_{\\mathrm{AON}}$")
    ax1.plot(lams, get_curve("trivago-clicks", "BasePoly_p2_sqrt_sym", "mean_phi_sub"),
             "-s", color=C_CYAN, markersize=2.6, lw=1.1, alpha=0.85, label="BasePoly $\\phi_{\\mathrm{sub}}$")
    ax1.plot(lams, get_curve("trivago-clicks", "CliqueExpansion_CG", "mean_phi_sub"),
             "--s", color=C_AMBER, markersize=2.6, lw=1.1, alpha=0.85, label="CliqueExp $\\phi_{\\mathrm{sub}}$")
    ax1.set_xscale("log")
    ax1.set_ylim(0.0, 0.40)
    ax1.set_xlabel("Regularization $\\lambda$", fontsize=7.1)
    ax1.set_ylabel("Mean Conductance ($\\downarrow$)", fontsize=7.1)
    ax1.set_title("(a) trivago Conductance ($n{=}36$)", fontsize=7.2, pad=5)
    ax1.grid(True, linestyle=":", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95,
               edgecolor="#D1D5DB", fontsize=5.3, handlelength=1.3)

    # --- Panel (b): Ground-Truth F1@AON on trivago & walmart (CE wins!) ---
    ax2.plot(lams, get_curve("trivago-clicks", "BasePoly_p2_sqrt_sym", "mean_f1_at_aon"),
             "-o", color=C_BLUE, markersize=3.0, lw=1.3, label="BasePoly (triv.)")
    ax2.plot(lams, get_curve("trivago-clicks", "CliqueExpansion_CG", "mean_f1_at_aon"),
             "--o", color=C_RED, markersize=2.8, lw=1.3, label="CliqueExp (triv.)")
    ax2.plot(lams, get_curve("walmart-trips", "BasePoly_p2_sqrt_sym", "mean_f1_at_aon"),
             "-^", color=C_CYAN, markersize=2.8, lw=1.15, label="BasePoly (walm.)")
    ax2.plot(lams, get_curve("walmart-trips", "CliqueExpansion_CG", "mean_f1_at_aon"),
             "--^", color=C_AMBER, markersize=2.8, lw=1.15, label="CliqueExp (walm.)")
    ax2.set_xscale("log")
    ax2.set_ylim(0.04, 0.85)
    ax2.set_xlabel("Regularization $\\lambda$", fontsize=7.1)
    ax2.set_ylabel("Community F1@AON ($\\uparrow$)", fontsize=7.1)
    ax2.set_title("(b) Community F1 (CE Wins)", fontsize=7.2, pad=5)
    ax2.grid(True, linestyle=":", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white",
               framealpha=0.95, edgecolor="#D1D5DB", fontsize=5.35, handlelength=1.1,
               columnspacing=0.6, borderpad=0.32)

    # --- Panel (c): Negative Conductance Boundaries (walmart & coauth-DBLP) ---
    ax3.plot(lams, get_curve("coauth-DBLP-full", "BasePoly_p2_sqrt_sym", "mean_phi_aon"),
             "-o", color=C_BLUE, markersize=3.0, lw=1.3, label="BasePoly (DBLP)")
    ax3.plot(lams, get_curve("coauth-DBLP-full", "CliqueExpansion_CG", "mean_phi_aon"),
             "--o", color=C_RED, markersize=2.8, lw=1.3, label="CliqueExp (DBLP)")
    ax3.plot(lams, get_curve("walmart-trips", "BasePoly_p2_sqrt_sym", "mean_phi_aon"),
             "-^", color=C_CYAN, markersize=2.8, lw=1.15, label="BasePoly (walm.)")
    ax3.plot(lams, get_curve("walmart-trips", "CliqueExpansion_CG", "mean_phi_aon"),
             "--^", color=C_AMBER, markersize=2.8, lw=1.15, label="CliqueExp (walm.)")
    ax3.set_xscale("log")
    ax3.set_ylim(0.14, 0.50)
    ax3.set_xlabel("Regularization $\\lambda$", fontsize=7.1)
    ax3.set_ylabel("Neutral $\\phi_{\\mathrm{AON}}$ ($\\downarrow$)", fontsize=7.1)
    ax3.set_title("(c) Neg. Boundaries (walmart, DBLP)", fontsize=7.2, pad=5)
    ax3.grid(True, linestyle=":", zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="center left", bbox_to_anchor=(0.01, 0.41), frameon=True, facecolor="white",
               framealpha=0.95, edgecolor="#D1D5DB", fontsize=5.2, handlelength=1.1, borderpad=0.28)

    save_and_verify(fig, "fig4_clustering_boundaries")


def main() -> None:
    setup_style()
    build_fig1_kernel_and_hardware()
    build_fig2_phase_diagram()
    build_fig3_cpu_vbk_dsfm()
    build_fig4_clustering_boundaries()
    print("ALL 4 FIGURES GENERATED AND VERIFIED (G41-2 PASS).")


if __name__ == "__main__":
    main()
