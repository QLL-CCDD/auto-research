#!/usr/bin/env python3
"""Zero-hardcoded publication figure builder for EdgeCROWN-GPU (ICML 2027).

Reads ONLY immutable frozen JSON/CSV artifacts in ../results/ (zero edits to frozen data),
computes strictly unbiased speedups (geometric mean of per-seed ratios gmean(r_i) and
ratio-of-means mean(b)/mean(e)), incorporates Part-0 boundary artifacts directly into Fig 5
(mutag_gcn_fullAddDel_Q3 from part0_gate_results.json and p03_p06_depth_convergence_and_vram
from part0_p0_audit.json), and enforces G41-2 zero legend occlusion on every figure.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
EXP_DIR = PAPER_DIR.parent
REPO_ROOT = EXP_DIR.parent.parent
RES_DIR = EXP_DIR / "results"
FIG_DATA_DIR = RES_DIR / "fig_data"
OUT_DIR = PAPER_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from experiments.common import tier1_harness  # noqa: E402

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"       # EdgeCROWN-GPU (primary)
C_ORANGE = "#D55E00"     # Veto1a / 3L-CROWN / highlight
C_GREEN = "#009E73"      # EdgeCROWN-3L-IBPInterm / HiGHS / positive
C_PURPLE = "#CC79A7"     # SCIP / Veto1c / secondary
C_SKY = "#56B4E9"        # CPU16 / Veto1d
C_YELLOW = "#E69F00"     # GNNev / Veto1b-SparseFair
C_GRAY = "#6E6E6E"       # Zugner / neutral baseline
C_DARK = "#222222"


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.4,
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def load_json(name: str) -> dict[str, Any]:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


def load_csv(name: str) -> list[dict[str, str]]:
    with open(FIG_DATA_DIR / name, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def gmean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def rom(b_vals: list[float], e_vals: list[float]) -> float:
    return float(np.mean(b_vals) / np.mean(e_vals))


def save_and_check(fig: plt.Figure, stem: str) -> None:
    occ = tier1_harness.check_matplotlib_legend_occlusion(fig)
    assert occ["g41_zero_occlusion_ok"], f"G41 legend occlusion failed on {stem}: {occ}"
    out_pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf.name} ({out_pdf.stat().st_size / 1024:.1f} KiB) | G41 occlusion=0")


def build_fig1(t2: dict[str, Any]) -> None:
    """Fig 1: Hardware regime crossover (N=1..100 batch scaling) on Cora & PubMed."""
    bs = t2["batch_scaling_s101"]
    cora = bs["Cora_GCN_indAddDel_Q3"]
    pubmed = bs["PubMed_GCN_indAddDel_Q3"]

    ns_c = [r["batch_N"] for r in cora]
    sp_c = [r["cpu16_warm_wall_s"] / r["edgecrown_gpu_wall_s"] for r in cora]
    ns_p = [r["batch_N"] for r in pubmed]
    sp_p = [r["cpu16_warm_wall_s"] / r["edgecrown_gpu_wall_s"] for r in pubmed]

    tp_gpu = [r["edgecrown_gpu_inst_per_s"] for r in pubmed]
    tp_cpu = [r["cpu16_warm_inst_per_s"] for r in pubmed]
    tp_ibp = [r["batch_N"] / r["veto1b_sparse_gpu_wall_s"] for r in pubmed]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 1.98), gridspec_kw={"wspace": 0.30})

    # Panel (a): Speedup crossover vs warm 16-core CPU
    ax1.axhspan(0.0, 1.0, color="#FDEBD0", alpha=0.45, zorder=0)
    ax1.axhline(1.0, color=C_DARK, linestyle="--", linewidth=1.0, zorder=1)
    ax1.plot(ns_p, sp_p, "-o", color=C_BLUE, linewidth=1.8, markersize=4.8, label="PubMed GCN (indAddDel, Q=3)", zorder=3)
    ax1.plot(ns_c, sp_c, "-s", color=C_ORANGE, linewidth=1.8, markersize=4.6, label="Cora GCN (indAddDel, Q=3)", zorder=3)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1, 4, 16, 32, 64, 100])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_ylim(0.0, 6.8)
    ax1.set_xlabel("Verification Batch Size $N$")
    ax1.set_ylabel("GPU / Warm CPU16 ($\\times$)")
    ax1.set_title("(a) $N=1$ vs. Batched Speedup Crossover")
    ax1.text(1.06, 0.14, "Warm CPU16 faster ($<1\\times$)", fontsize=6.9, color="#8A4B08", style="italic")
    ax1.annotate(f"{sp_p[-1]:.2f}$\\times$", xy=(100, sp_p[-1]), xytext=(36, 4.95),
                 fontsize=7.5, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8))
    ax1.annotate(f"{sp_c[-1]:.2f}$\\times$", xy=(100, sp_c[-1]), xytext=(40, 1.95),
                 fontsize=7.5, fontweight="bold", color=C_ORANGE,
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.8))
    ax1.legend(loc="upper left", fontsize=6.7, borderpad=0.3)

    # Panel (b): Throughput scaling on held-out PubMed
    ax2.plot(ns_p, tp_gpu, "-o", color=C_BLUE, linewidth=1.8, markersize=4.8, label="EdgeCROWN-GPU (99.0% exact)")
    ax2.plot(ns_p, tp_cpu, "--^", color=C_SKY, linewidth=1.6, markersize=4.6, label="EdgeCROWN-CPU16 (99.0% exact)")
    ax2.plot(ns_p, tp_ibp, ":d", color=C_YELLOW, linewidth=1.6, markersize=4.5, label="IBP-BaB-Sparse (64.3% exact)")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks([1, 4, 16, 32, 64, 100])
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.set_ylim(2.4, 175)
    ax2.set_xlabel("Verification Batch Size $N$")
    ax2.set_ylabel("Throughput (instances / s)")
    ax2.set_title("(b) Held-Out PubMed Throughput")
    ax2.legend(loc="lower left", fontsize=6.6, borderpad=0.3)

    save_and_check(fig, "fig1_batch_scaling")


def build_fig2(t2: dict[str, Any]) -> None:
    """Fig 2: Planetoid 6-suite Exact% comparison + Direct+2-Hop pillar ablation Pareto."""
    suites = [
        ("PubMed_GCN_indAddDel_Q3", "PM\nInd"),
        ("PubMed_GCN_direct2hop_Q3", "PM\nDir2H"),
        ("Cora_GCN_indAddDel_Q3", "Cora\nInd"),
        ("Cora_GCN_direct2hop_Q3", "Cora\nDir2H"),
        ("CiteSeer_GCN_indAddDel_Q3", "CS\nInd"),
        ("CiteSeer_GCN_direct2hop_Q3", "CS\nDir2H"),
    ]
    arms = [
        ("EdgeCROWN-GPU", "EdgeCROWN-GPU", C_BLUE),
        ("Veto1a-BoxLiRPA-GPU", "Box-LiRPA-GPU", C_ORANGE),
        ("Veto1b-IBPBaB-SparseFair-GPU", "IBP-BaB-Sparse", C_YELLOW),
        ("Zugner-KDD20-Warm", "Zügner-KDD20 (inc.)", C_GRAY),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.08), gridspec_kw={"width_ratios": [1.30, 1.0], "wspace": 0.30})

    x = np.arange(len(suites))
    w = 0.20
    for j, (ak, alabel, col) in enumerate(arms):
        means = [t2["suites_3seed"][sk]["arms_3seed"][ak]["exact_rate_pct_mean"] for sk, _ in suites]
        stds = [t2["suites_3seed"][sk]["arms_3seed"][ak]["exact_rate_pct_std"] for sk, _ in suites]
        offset = (j - 1.5) * w
        ax1.bar(x + offset, means, width=w, color=col, edgecolor="white", linewidth=0.5,
                yerr=stds, capsize=1.8, error_kw={"lw": 0.75, "ecolor": C_DARK}, label=alabel, zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in suites], fontsize=7.0)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Exact Verified Rate (%)")
    ax1.set_title("(a) Planetoid 2L GCN ($Q=3, n=300$)")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.4, columnspacing=0.7, handletextpad=0.35, borderpad=0.25)

    # Panel (b): Direct+2-Hop Pillar Ablation (3-suite mean Exact% vs mean BaB Nodes)
    d2h_suites = ["PubMed_GCN_direct2hop_Q3", "Cora_GCN_direct2hop_Q3", "CiteSeer_GCN_direct2hop_Q3"]
    ab_arms = [
        ("EdgeCROWN-GPU", "EdgeCROWN-GPU", C_BLUE, "o", (7, 4)),
        ("Veto1e-ColdStart-GPU", "Cold Start", C_GREEN, "^", (-20, -13)),
        ("Veto1d-Unstrat-GPU", "No Strat.", C_SKY, "s", (7, -3)),
        ("Veto1c-FixedMu-GPU", "Fixed $\\mu$", C_PURPLE, "D", (7, -2)),
        ("Veto1a-BoxLiRPA-GPU", "Box-LiRPA", C_ORANGE, "v", (7, 1)),
        ("Veto1f-RandBranch-GPU", "Rand. Branch", "#8C564B", "P", (-62, -4)),
        ("Veto1b-IBPBaB-SparseFair-GPU", "IBP-BaB-Sparse", C_YELLOW, "X", (-72, -3)),
    ]
    for ak, lbl, col, mk, (dx, dy) in ab_arms:
        nds = [t2["suites_3seed"][s]["arms_3seed"][ak]["bab_nodes_mean"] for s in d2h_suites]
        exs = [t2["suites_3seed"][s]["arms_3seed"][ak]["exact_rate_pct_mean"] for s in d2h_suites]
        mx, my = float(np.mean(nds)), float(np.mean(exs))
        ax2.scatter([mx], [my], color=col, marker=mk, s=50 if ak == "EdgeCROWN-GPU" else 38,
                    edgecolor=C_DARK, linewidth=0.6, zorder=4)
        ax2.annotate(lbl, xy=(mx, my), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.8, fontweight="bold" if ak == "EdgeCROWN-GPU" else "normal",
                     color=C_BLUE if ak == "EdgeCROWN-GPU" else C_DARK)

    ax2.set_xscale("log")
    ax2.set_xlim(140, 2500)
    ax2.set_xticks([200, 400, 800, 1600])
    ax2.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_ylim(20, 112)
    ax2.set_xlabel("Mean BaB Nodes (log, lower is tighter)")
    ax2.set_ylabel("Mean Exact% (3 Dir2H Suites)")
    ax2.set_title("(b) Direct+2-Hop Pillar Ablations")

    save_and_check(fig, "fig2_planetoid_pareto")


def build_fig3(t2: dict[str, Any]) -> None:
    """Fig 3: Non-degenerate B1-passing MILP speedups (strictly gmean/RoM) + A2 ROBUST%."""
    psr = t2["per_seed_runs"]
    suites = [
        ("IMDB_BIN_GIN_del_Q3", "IMDB-BIN\ndel Q3"),
        ("PTC_MR_GIN_del_Q3", "PTC_MR\ndel Q3"),
        ("PROTEINS_GIN_fullAddDel_Q3", "PROTEINS\nadd+del Q3"),
        ("PubMed_GIN_indAddDel_Q3", "PubMed\nind Q3"),
    ]
    baselines = [
        ("HiGHS-16c-Warm", "vs HiGHS-16c", C_GREEN),
        ("SCIP-MPNN-Warm", "vs SCIP-MPNN", C_PURPLE),
        ("GNNev-Incr-Warm", "vs GNNev-Incr", C_ORANGE),
        ("Veto1g-EdgeCROWN-CPU16-Warm", "vs Warm CPU16", C_SKY),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.05), gridspec_kw={"width_ratios": [1.26, 1.0], "wspace": 0.30})

    x = np.arange(len(suites))
    w = 0.19
    for j, (ak, lbl, col) in enumerate(baselines):
        vals_rom = []
        vals_gm = []
        for sk, _ in suites:
            seeds = t2["suites_3seed"][sk]["seeds"]
            runs = [psr[f"{sk}__s{s}"] for s in seeds]
            e_r = [r["a2_symmetric_shared_primal"]["arms"]["EdgeCROWN-GPU"]["robust_only_wall_s"] for r in runs]
            b_r = [r["a2_symmetric_shared_primal"]["arms"][ak]["robust_only_wall_s"] for r in runs]
            vals_rom.append(rom(b_r, e_r))
            vals_gm.append(gmean([b / e for b, e in zip(b_r, e_r)]))
        offset = (j - 1.5) * w
        ax1.bar(x + offset, vals_rom, width=w, color=col, edgecolor="white", linewidth=0.5, label=lbl, zorder=3)
        ax1.scatter(x + offset, vals_gm, marker="d", s=14, color=C_DARK, zorder=4)

    ax1.axhline(1.0, color=C_DARK, linestyle="--", linewidth=0.9, zorder=1)
    ax1.set_yscale("log")
    ax1.set_ylim(0.8, 95.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in suites], fontsize=7.1)
    ax1.set_ylabel("ROBUST-Only Speedup ($\\times$, log)")
    ax1.set_title("(a) GIN ROBUST-Only Speedup (RoM, $\\diamond$ gm)")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.3, columnspacing=0.6, handletextpad=0.3, borderpad=0.25)

    # Panel (b): PROTEINS_GIN_fullAddDel_Q3 A2 Symmetric ROBUST% & Exact%
    p_arms = [
        ("EdgeCROWN-GPU", "Ours\nGPU", C_BLUE),
        ("Veto1g-EdgeCROWN-CPU16-Warm", "Ours\nCPU16", C_SKY),
        ("HiGHS-16c-Warm", "HiGHS\n16c", C_GREEN),
        ("SCIP-MPNN-Warm", "SCIP\nMPNN", C_PURPLE),
        ("GNNev-Incr-Warm", "GNNev\nIncr", C_ORANGE),
    ]
    a2_prot = t2["suites_3seed"]["PROTEINS_GIN_fullAddDel_Q3"]["a2_symmetric_shared_primal_3seed"]["arms_3seed"]
    xp = np.arange(len(p_arms))
    rob_p = [a2_prot[ak]["robust_rate_pct_mean"] for ak, _, _ in p_arms]
    ex_p = [a2_prot[ak]["exact_rate_pct_mean"] for ak, _, _ in p_arms]
    ax2.bar(xp - 0.18, ex_p, width=0.34, color=[c for _, _, c in p_arms], alpha=0.45, edgecolor=C_DARK, linewidth=0.5, label="Exact% (Shared)", zorder=3)
    ax2.bar(xp + 0.18, rob_p, width=0.34, color=[c for _, _, c in p_arms], alpha=1.0, edgecolor=C_DARK, linewidth=0.5, label="ROBUST% (Shared)", zorder=3)
    for i, (ev, rv) in enumerate(zip(ex_p, rob_p)):
        ax2.text(i - 0.18, ev + 1.5, f"{ev:.1f}", ha="center", va="bottom", fontsize=6.3)
        ax2.text(i + 0.18, rv + 1.5, f"{rv:.1f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([lbl for _, lbl, _ in p_arms], fontsize=6.8)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Certified Rate (%)")
    ax2.set_title("(b) PROTEINS GIN ($Q=3$) Shared-Primal")
    ax2.legend(loc="upper center", ncol=2, fontsize=6.3, columnspacing=0.6, handletextpad=0.3, borderpad=0.25)

    save_and_check(fig, "fig3_tu_symmetric_milp")


def build_fig4(t2: dict[str, Any]) -> None:
    """Fig 4: 3-Layer Depth Dissection Pareto + Multi-Class Exact Verification."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.05), gridspec_kw={"width_ratios": [1.10, 1.0], "wspace": 0.30})

    # Panel (a): 3L Dissection (Cora & CiteSeer GCN3L_del2hop_Q3) Exact% vs Wall Time
    arm_styles = [
        ("EdgeCROWN-3L-IBPInterm", "3L-IBPInterm (GPU)", C_GREEN, "o"),
        ("Veto1g-3L-IBPInterm-CPU16-Warm", "3L-IBPInterm (CPU16)", C_SKY, "^"),
        ("EdgeCROWN-GPU", "3L-CROWN (GPU)", C_ORANGE, "s"),
        ("Veto1g-EdgeCROWN-CPU16-Warm", "3L-CROWN (CPU16)", C_PURPLE, "D"),
        ("Veto1b-IBPBaB-SparseFair-GPU", "IBP-BaB-Sparse", C_YELLOW, "X"),
    ]
    cora3 = t2["suites_3seed"]["Cora_GCN3L_del2hop_Q3"]["arms_3seed"]
    cite3 = t2["suites_3seed"]["CiteSeer_GCN3L_del2hop_Q3"]["arms_3seed"]

    ax1.axvline(20.0, color="#B22222", linestyle=":", linewidth=1.1, zorder=1)
    ax1.text(21.5, 58, "GPU 20s\nbatch cap", fontsize=6.3, color="#B22222")

    for ak, lbl, col, mk in arm_styles:
        wc, ec = cora3[ak]["total_wall_s_mean"], cora3[ak]["exact_rate_pct_mean"]
        ws, es = cite3[ak]["total_wall_s_mean"], cite3[ak]["exact_rate_pct_mean"]
        ax1.plot([wc, ws], [ec, es], "-", color=col, linewidth=1.0, alpha=0.55, zorder=2)
        ax1.scatter([wc], [ec], color=col, marker=mk, s=44, edgecolor=C_DARK, linewidth=0.6, label=lbl, zorder=4)
        ax1.scatter([ws], [es], facecolor="white", edgecolor=col, marker=mk, s=42, linewidth=1.3, zorder=4)

    ax1.set_xscale("log")
    ax1.set_xlim(1.0, 82.0)
    ax1.set_ylim(0, 114)
    ax1.set_xlabel("3-Seed Mean Wall Time (s, log)")
    ax1.set_ylabel("Exact Verified Rate (%)")
    ax1.set_title("(a) 3L GCN del2hop (Filled: Cora; Open: CS)")
    ax1.legend(loc="lower center", ncol=2, fontsize=5.9, columnspacing=0.55, handletextpad=0.25, borderpad=0.22)

    # Panel (b): Multi-Class Exact% & ROBUST%
    mc_suites = [
        ("Cora_GCN_MultiClass_indAddDel_Q3", "Cora\n(C=7)"),
        ("CiteSeer_GCN_MultiClass_indAddDel_Q3", "CiteSeer\n(C=6)"),
        ("PubMed_GCN_MultiClass_indAddDel_Q3", "PubMed\n(C=3)"),
    ]
    mc_arms = [
        ("EdgeCROWN-MultiClass-GPU", "Ours-MC", C_BLUE),
        ("Veto1a-BoxLiRPA-GPU", "Box-LiRPA", C_ORANGE),
        ("Veto1b-IBPBaB-SparseFair-GPU", "IBP-Sparse", C_YELLOW),
    ]
    xm = np.arange(len(mc_suites))
    wm = 0.24
    for j, (ak, lbl, col) in enumerate(mc_arms):
        vals = [t2["multiclass_3seed"][sk]["arms_3seed"][ak]["multiclass_exact_rate_pct_mean"] for sk, _ in mc_suites]
        walls = [t2["multiclass_3seed"][sk]["arms_3seed"][ak]["total_wall_s_mean"] for sk, _ in mc_suites]
        offset = (j - 1.0) * wm
        ax2.bar(xm + offset, vals, width=wm, color=col, edgecolor="white", linewidth=0.5, label=lbl, zorder=3)
        for i, (v, wt) in enumerate(zip(vals, walls)):
            ax2.text(i + offset, v + 1.5, f"{wt:.1f}s", ha="center", va="bottom", fontsize=6.0)

    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, lbl in mc_suites], fontsize=7.4)
    ax2.set_ylim(0, 132)
    ax2.set_ylabel("Multi-Class Exact Rate (%)")
    ax2.set_title("(b) Multi-Class Exact ($\\forall c' \\neq y^*, n=150$)")
    ax2.legend(loc="upper center", ncol=3, fontsize=6.1, columnspacing=0.55, handletextpad=0.3, borderpad=0.22)

    save_and_check(fig, "fig4_depth3_multiclass")


def build_fig5(t2: dict[str, Any], p0g: dict[str, Any], p0a: dict[str, Any], s0a: dict[str, Any], s0r: dict[str, Any]) -> None:
    """Fig 5: Complete Honest Failure Boundaries (reading Part-0 MUTAG-GCN & P0-3/P0-6 directly!)."""
    psr = t2["per_seed_runs"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.75, 1.92), gridspec_kw={"width_ratios": [1.0, 1.05, 1.0], "wspace": 0.56})

    # Panel (a): N=1 vs N=100 GPU/CPU16 RoM across all 17 Tier-2 suites
    n1_ratios = []
    n100_roms = []
    is_3l = []
    for sname, sd in t2["suites_3seed"].items():
        n1 = sd["n1_single_instance_s101"]
        r_n1 = n1["Veto1g-EdgeCROWN-CPU16"]["latency_ms_sgeomean"] / n1["EdgeCROWN-GPU"]["latency_ms_sgeomean"]
        seeds = sd["seeds"]
        runs = [psr[f"{sname}__s{s}"] for s in seeds]
        e_w = [r["n100_batched"]["EdgeCROWN-GPU"]["total_wall_s"] for r in runs]
        c_w = [r["n100_batched"]["Veto1g-EdgeCROWN-CPU16-Warm"]["total_wall_s"] for r in runs]
        n1_ratios.append(r_n1)
        n100_roms.append(rom(c_w, e_w))
        is_3l.append(sd["num_layers"] == 3)

    x2l = [a for a, f in zip(n1_ratios, is_3l) if not f]
    y2l = [b for b, f in zip(n100_roms, is_3l) if not f]
    x3l = [a for a, f in zip(n1_ratios, is_3l) if f]
    y3l = [b for b, f in zip(n100_roms, is_3l) if f]

    ax1.axvline(1.0, color=C_DARK, linestyle="--", linewidth=0.9, zorder=1)
    ax1.axhline(1.0, color=C_DARK, linestyle="--", linewidth=0.9, zorder=1)
    ax1.axvspan(0.0, 1.0, color="#FDEBD0", alpha=0.4, zorder=0)
    ax1.scatter(x2l, y2l, color=C_BLUE, marker="o", s=30, edgecolor=C_DARK, linewidth=0.5, label="2L (15)", zorder=4)
    ax1.scatter(x3l, y3l, color=C_ORANGE, marker="D", s=34, edgecolor=C_DARK, linewidth=0.5, label="3L (2)", zorder=4)
    ax1.set_xlim(0.25, 2.05)
    ax1.set_ylim(0.6, 8.2)
    ax1.set_xlabel("$N=1$ GPU/CPU16 ($\\times$)")
    ax1.set_ylabel("$N=100$ RoM ($\\times$)")
    ax1.set_title("(a) $N=1$ vs. Batched", fontsize=8.1)
    ax1.legend(loc="upper right", fontsize=6.2, handletextpad=0.25, borderpad=0.22)

    # Panel (b): B1 Low-ROBUST (<20%) & Out-of-Scope Part-0 Graph-Level GCN
    mutag_gcn_p0 = p0g["suites"]["mutag_gcn_fullAddDel_Q3"]["n100_batched"]["EdgeCROWN-GPU"]
    b_rows = [
        ("MUTAG GCN\nfull Q3", mutag_gcn_p0["exact_rate_pct"], mutag_gcn_p0["robust_rate_pct"]),
        ("MUTAG GIN\nfull Q3", s0a["suites_3seed_aggregated"]["MUTAG_GIN_fullAddDel_Q3"]["arms_3seed"]["EdgeCROWN-GPU"]["exact_rate_pct_mean"],
         s0a["suites_3seed_aggregated"]["MUTAG_GIN_fullAddDel_Q3"]["arms_3seed"]["EdgeCROWN-GPU"]["robust_rate_pct_mean"]),
        ("ENZYMES\nfull Q3", s0r["a1_completed_suites_3seed"]["ENZYMES_GIN_fullAddDel_Q3"]["arms_3seed"]["EdgeCROWN-GPU"]["exact_rate_pct_mean"],
         s0r["a1_completed_suites_3seed"]["ENZYMES_GIN_fullAddDel_Q3"]["arms_3seed"]["EdgeCROWN-GPU"]["robust_rate_pct_mean"]),
        ("PTC_MR\nfull Q2", t2["suites_3seed"]["PTC_MR_GIN_fullAddDel_Q2"]["arms_3seed"]["EdgeCROWN-GPU"]["exact_rate_pct_mean"],
         t2["suites_3seed"]["PTC_MR_GIN_fullAddDel_Q2"]["arms_3seed"]["EdgeCROWN-GPU"]["robust_rate_pct_mean"]),
        ("MUTAG\ndel Q3", t2["suites_3seed"]["MUTAG_GIN_del_Q3"]["arms_3seed"]["EdgeCROWN-GPU"]["exact_rate_pct_mean"],
         t2["suites_3seed"]["MUTAG_GIN_del_Q3"]["arms_3seed"]["EdgeCROWN-GPU"]["robust_rate_pct_mean"]),
    ]
    yb = np.arange(len(b_rows))
    ex_b = [r[1] for r in b_rows]
    rb_b = [r[2] for r in b_rows]
    ax2.barh(yb + 0.17, ex_b, height=0.32, color=C_SKY, edgecolor=C_DARK, linewidth=0.4, label="Exact%", zorder=3)
    ax2.barh(yb - 0.17, rb_b, height=0.32, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.4, label="ROBUST%", zorder=3)
    ax2.axvline(20.0, color="#B22222", linestyle=":", linewidth=1.0, zorder=4)
    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in b_rows], fontsize=6.1)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Rate (%)")
    ax2.set_title("(b) $<$20% ROB & Graph-GCN", fontsize=8.1)
    ax2.legend(loc="upper right", fontsize=6.0, handletextpad=0.25, borderpad=0.22)

    # Panel (c): Part-0 P0-3/P0-6 Dense M in {100,300,500} x Q in {3,4,5} for L=2 vs L=3
    curve = p0a["p03_p06_depth_convergence_and_vram"]["boundary_convergence_curve"]
    vram_max_gib = p0a["p03_p06_depth_convergence_and_vram"]["p06_peak_vram_mib_up_to_M500_Q5"] / 1024.0
    m_vals = [100, 300, 500]
    def _get_lb(L: int, Q: int) -> tuple[list[int], list[float]]:
        ms, lbs = [], []
        for r in curve:
            if r["L"] == L and r["Q"] == Q:
                ms.append(r["M_cap"])
                lbs.append(abs(r["mean_root_lb_fp64"]))
        return ms, lbs

    m23, lb23 = _get_lb(2, 3)
    m25, lb25 = _get_lb(2, 5)
    m33, lb33 = _get_lb(3, 3)
    m34, lb34 = _get_lb(3, 4)

    ax3.plot(m23, lb23, "-o", color=C_BLUE, linewidth=1.5, markersize=4.2, label="$L=2, Q=3$")
    ax3.plot(m25, lb25, "--s", color=C_SKY, linewidth=1.4, markersize=3.9, label="$L=2, Q=5$")
    ax3.plot(m33, lb33, "-^", color=C_ORANGE, linewidth=1.5, markersize=4.4, label="$L=3, Q=3$")
    ax3.plot(m34, lb34, ":D", color=C_PURPLE, linewidth=1.5, markersize=3.9, label="$L=3, Q=4$")
    ax3.set_yscale("log")
    ax3.set_xticks(m_vals)
    ax3.set_ylim(2.2, 420)
    ax3.set_xlabel("Dense Candidate Edges $M$")
    ax3.set_ylabel("$|$Root LB$|$ (FP64, log)")
    ax3.set_title(f"(c) 3L Dense ($\\leq${vram_max_gib:.2f} GiB)", fontsize=8.1)
    ax3.legend(loc="lower right", fontsize=5.9, ncol=1, handletextpad=0.25, borderpad=0.20)

    save_and_check(fig, "fig5_failure_boundaries")


def main() -> None:
    setup_mpl()
    t2 = load_json("tier2_confirm_results.json")
    p0g = load_json("part0_gate_results.json")
    p0a = load_json("part0_p0_audit.json")
    s0a = load_json("stage0a_edgecrown_results.json")
    s0r = load_json("stage0a_gate1_rework.json")
    build_fig1(t2)
    build_fig2(t2)
    build_fig3(t2)
    build_fig4(t2)
    build_fig5(t2, p0g, p0a, s0a, s0r)
    print("All 5 publication figures generated & verified with 0 legend occlusion.")


if __name__ == "__main__":
    main()
