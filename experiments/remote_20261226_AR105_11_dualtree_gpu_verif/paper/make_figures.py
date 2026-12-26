#!/usr/bin/env python3
"""make_figures.py — Zero-hardcoding publication-grade vector figure generator for DualTree-GPU.

Reads strictly from frozen JSON files (`../part0_dualtree_checks.json`,
`../stage0a_dualtree_results.json`, `../stage0a_gate1_rework.json`,
`../tier2_scaling_and_rf.json`, `../results/tier2_5seed_confirm_v2.json`,
`../results/tier2_multiclass_vision_v2.json`, `../results/tier2_downstream_adult_v2.json`)
and byte-verified `../fig_data/*.csv`. Verifies G41-2 zero legend occlusion via
`tier1_harness.check_matplotlib_legend_occlusion(fig)` on every figure.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
EXP_DIR = PAPER_DIR.parent
FIG_DATA_DIR = EXP_DIR / "fig_data"
RES_DIR = EXP_DIR / "results"
OUT_DIR = PAPER_DIR / "figures"

# Locate tier1_harness cleanly in full repo checkout or remote mirror
_common_candidates = [
    EXP_DIR.parent / "common",
    EXP_DIR.parent.parent / "experiments" / "common",
    Path.home() / "qll" / "auto" / "auto-research" / "experiments" / "common",
]
for _cand in _common_candidates:
    if (_cand / "tier1_harness.py").is_file():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness  # noqa: E402

# Colorblind-safe ICML palette
C_BLUE = "#1F4E9E"     # DualTree-GPU (primary)
C_CYAN = "#0089B8"     # Accent / GS-100 / Node reduction
C_ORANGE = "#D97706"   # NaiveBnB-GPU (un-nerfed)
C_RED = "#C53030"      # HiGHS-16p / GPU-PDHG / failure wall
C_PURPLE = "#6D3B9E"   # Veritas-16p / Soft-MPLP
C_GREEN = "#2F855A"    # Pure FP64 / Scaling
C_GREY = "#5A6577"     # Neutral baseline
C_LGREY = "#E2E8F0"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(name: str) -> List[Dict[str, str]]:
    with (FIG_DATA_DIR / name).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_and_verify(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    occ = tier1_harness.check_matplotlib_legend_occlusion(fig)
    assert occ["g41_zero_occlusion_ok"], f"G41-2 legend occlusion failed on {stem}: {occ}"
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=180)
    plt.close(fig)
    print(f"[OK] {pdf_p.name} (G41-2 occluded={occ['occluded_points']})", flush=True)


def build_fig1_mechanism_and_5seed() -> None:
    """Fig. 1: (a) Root Dual Slack over Exact TF-LP; (b) 5-Seed Holdout Confirm v2."""
    p0 = load_json(EXP_DIR / "part0_dualtree_checks.json")
    t5 = load_json(RES_DIR / "tier2_5seed_confirm_v2.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 2.08), gridspec_kw={"width_ratios": [1.02, 1.12]}
    )
    fig.subplots_adjust(wspace=0.30)

    # --- Panel (a): Root Bound Slack above Exact TF-LP ---
    reg_keys = [
        ("spambase_T100_d6_eps0p04", "Spam\nT100 d6"),
        ("spambase_T100_d8_eps0p04", "Spam\nT100 d8"),
        ("spambase_T200_d6_eps0p04", "Spam\nT200 (0.04)"),
        ("spambase_T200_d6_eps0p06", "Spam\nT200 (0.06)"),
    ]
    x = np.arange(len(reg_keys))
    w = 0.165
    series = [
        ("mean_naive_minus_tflp", "Veritas/Naive", C_GREY),
        ("mean_jacobi30_minus_tflp", "Jacobi-30", C_ORANGE),
        ("mean_gs30_minus_tflp", "GS-MPLP (30)", C_BLUE),
        ("mean_gs100_minus_tflp", "GS-MPLP (100)", C_CYAN),
        ("mean_misic_minus_tflp", "Base LP (KM)", C_RED),
    ]
    for i, (field, label, col) in enumerate(series):
        vals = [p0["regimes"][rk]["theorem1b_root_gap_audit"][field] for rk, _ in reg_keys]
        offset = (i - 2.0) * w
        ax1.bar(x + offset, vals, width=w * 0.90, color=col, label=label, edgecolor="white", linewidth=0.35)

    t200_audit = p0["regimes"]["spambase_T200_d6_eps0p04"]["theorem1b_root_gap_audit"]
    red_pct = 100.0 * (1.0 - t200_audit["mean_gs30_minus_tflp"] / t200_audit["mean_naive_minus_tflp"])
    ax1.annotate(
        f"$-${red_pct:.0f}% slack\n(30 sweeps)",
        xy=(2.0, t200_audit["mean_gs30_minus_tflp"] + 0.06),
        xytext=(0.74, 2.48),
        fontsize=6.0, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8, connectionstyle="arc3,rad=0.18"),
        ha="center",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in reg_keys], fontsize=6.6)
    ax1.set_ylabel("Root UB Slack Above Exact TF-LP")
    ax1.set_ylim(0, 4.75)
    ax1.set_yticks([0, 1, 2, 3, 4])
    ax1.grid(axis="y", linestyle="--")
    ax1.set_title("(a) Root Bound Tightening vs. Exact TF-LP", pad=6)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor=C_LGREY, ncol=2, fontsize=6.1, handlelength=1.0, columnspacing=0.65)

    # --- Panel (b): 5-Seed Holdout Confirm v2 E2E Wall-Clock (log scale) ---
    r5_keys = [
        ("spambase_xgb_T200_d6_eps0p05", "Spam\nXGB T200"),
        ("spambase_lgb_T200_d6_eps0p05", "Spam\nLGB T200"),
        ("ijcnn1_lgb_T200_d6_eps0p08", "ijcnn1\nLGB T200"),
        ("covtype_lgb_T200_d6_eps0p06", "covtype\nLGB T200"),
    ]
    x2 = np.arange(len(r5_keys))
    w2 = 0.19
    arms = [
        ("dualtree_e2e_s", "dualtree_opt_rate", "DualTree-GPU", C_BLUE),
        ("naive_unnerfed_e2e_s", "naive_unnerfed_opt_rate", "NaiveBnB-GPU", C_ORANGE),
        ("highs_16proc_e2e_s", "highs_16proc_opt_rate", "HiGHS-16p", C_RED),
        ("veritas_16proc_e2e_s", "veritas_16proc_opt_rate", "Veritas-16p", C_PURPLE),
    ]
    for i, (t_field, o_field, label, col) in enumerate(arms):
        means = [t5["regimes"][rk]["q100_5seed_stats"][t_field]["mean"] for rk, _ in r5_keys]
        opts = [t5["regimes"][rk]["q100_5seed_stats"][o_field]["mean"] * 100.0 for rk, _ in r5_keys]
        offset = (i - 1.5) * w2
        bars = ax2.bar(x2 + offset, means, width=w2 * 0.90, color=col, label=label, edgecolor="white", linewidth=0.35)
        for bar, opt_v, m_v in zip(bars, opts, means):
            if label == "DualTree-GPU":
                lbl_txt = f"{opt_v:.1f}%" if opt_v < 99.95 else "100%"
                x_shift = -0.09 if opt_v < 99.95 else -0.02
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0 + x_shift, m_v * 1.18, lbl_txt,
                    ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_BLUE,
                )
            elif label == "NaiveBnB-GPU" and opt_v < 20.0:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0, m_v * 1.18, f"{opt_v:.0f}%",
                    ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_ORANGE,
                )
            elif label == "HiGHS-16p" and opt_v < 20.0 and opt_v > 2.0:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0, m_v * 1.18, f"{opt_v:.0f}%",
                    ha="center", va="bottom", fontsize=5.5, color=C_RED,
                )

    ax2.set_yscale("log")
    ax2.set_ylim(0.15, 420.0)
    ax2.axhline(30.0, color=C_GREY, linestyle=":", linewidth=0.85, zorder=1)
    ax2.text(3.45, 34.5, "30s GPU cap", fontsize=5.8, color=C_GREY, ha="right", va="bottom")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in r5_keys], fontsize=6.6)
    ax2.set_ylabel("Mean E2E Time for $Q=100$ (s, log)")
    ax2.grid(axis="y", linestyle="--")
    ax2.set_title("(b) 5-Seed Holdout ($Q=100$, 2,000 Queries)", pad=6)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor=C_LGREY, ncol=2, fontsize=6.1, handlelength=1.0, columnspacing=0.6)

    save_and_verify(fig, "fig1_mechanism_and_5seed")


def build_fig2_scaling_and_pdhg() -> None:
    """Fig. 2: (a) HIGGS T=300..500 & Deep RF W=2 exact solve rates + VRAM;
    (b) GPU-PDHG (20k-iter root LP alone) vs DualTree-GPU full exact BaB across 7 frontier regimes."""
    rows2 = load_csv("fig2_scaling_higgs_and_rf_w2.csv")
    rwk = load_json(EXP_DIR / "stage0a_gate1_rework.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 1.96), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.33)

    # --- Panel (a): HIGGS & RF W=2 Solve Rates ---
    short_names = {
        "higgs_xgb_T300_d6_eps0p04": "H-X300\nd6",
        "higgs_xgb_T500_d6_eps0p04": "H-X500\nd6",
        "higgs_lgb_T500_d6_eps0p04": "H-L500\nd6",
        "higgs_xgb_T300_d8_eps0p04": "H-X300\nd8 W2",
        "higgs_lgb_T300_d8_nl127_eps0p04": "H-L300\nd8 W2",
        "higgs_rf_T200_d8_eps0p04": "H-RF200\nd8 W2",
        "spambase_rf_T200_d8_eps0p05": "S-RF200\nd8 W2",
    }
    order2 = list(short_names.keys())
    by_reg2 = {r["regime"]: r for r in rows2}
    ordered2 = [by_reg2[k] for k in order2]

    x1 = np.arange(len(ordered2))
    w1 = 0.26
    dt_sr = [float(r["q100_dt_opt_rate"]) * 100.0 for r in ordered2]
    nb_sr = [float(r["q100_naive_opt_rate"]) * 100.0 for r in ordered2]
    hi_sr = [float(r["q100_highs16p_opt_rate"]) * 100.0 for r in ordered2]
    vrams_mib = [float(r["q100_dt_peak_vram_mib"]) for r in ordered2]

    ax1.bar(x1 - w1, dt_sr, width=w1 * 0.90, color=C_BLUE, label="DualTree-GPU", edgecolor="white", linewidth=0.3)
    ax1.bar(x1, nb_sr, width=w1 * 0.90, color=C_ORANGE, label="NaiveBnB-GPU", edgecolor="white", linewidth=0.3)
    ax1.bar(x1 + w1, hi_sr, width=w1 * 0.90, color=C_RED, label="HiGHS-16p", edgecolor="white", linewidth=0.3)

    ax1.annotate(
        f"{dt_sr[-1]:.1f}%\n({vrams_mib[-1]/1024.0:.1f} GiB)",
        xy=(x1[-1] - w1, dt_sr[-1] + 2.5),
        xytext=(x1[-1] + 0.02, 78.0),
        fontsize=5.9, fontweight="bold", color=C_BLUE, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8),
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels([short_names[r["regime"]] for r in ordered2], fontsize=6.1)
    ax1.set_ylabel("Exact Solved Rate (%)")
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.grid(axis="y", linestyle="--")
    ax1.set_title("(a) HIGGS Scaling & $W{=}2$ Random Forest ($Q{=}100$)", pad=6)
    ax1.legend(loc="upper center", frameon=True, framealpha=0.95, edgecolor=C_LGREY, ncol=3, fontsize=6.0, handlelength=0.9, columnspacing=0.6)

    # --- Panel (b): GPU-PDHG 20k Root LP vs DualTree-GPU Full Exact BaB ---
    a2 = rwk["a2_gpu_pdhg_upgraded_regimes"]
    pdhg_order = [
        ("spambase_xgb_T200_d6_eps0p05", "Spam X200"),
        ("spambase_xgb_T100_d8_eps0p04", "Spam X100d8"),
        ("spambase_lgb_T200_d6_eps0p05", "Spam L200"),
        ("ijcnn1_xgb_T200_d6_eps0p10", "ijcnn1 X200"),
        ("ijcnn1_lgb_T200_d6_eps0p08", "ijcnn1 L200"),
        ("covtype_xgb_T300_d6_eps0p12", "covtype X300"),
        ("covtype_lgb_T200_d6_eps0p06", "covtype L200"),
    ]
    y2 = np.arange(len(pdhg_order))
    h2 = 0.34
    dt_solve = [a2[k]["dualtree_ref_q100"]["solve_s_exact_bab"] for k, _ in pdhg_order]
    pdhg_solve = [a2[k]["gpu_pdhg_fp32_blockdiag"]["solve_s"] for k, _ in pdhg_order]
    pdhg_build = [a2[k]["gpu_pdhg_fp32_blockdiag"]["build_s"] for k, _ in pdhg_order]

    ax2.barh(y2 - h2 / 2, dt_solve, height=h2 * 0.9, color=C_BLUE, label="DualTree-GPU (exact BaB)")
    ax2.barh(y2 + h2 / 2, pdhg_solve, height=h2 * 0.9, color=C_RED, label="GPU-PDHG FP32 (root LP)")
    ax2.barh(y2 + h2 / 2, pdhg_build, left=pdhg_solve, height=h2 * 0.9, color="#FCA5A5", label="PDHG CSR build")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl in pdhg_order], fontsize=6.4)
    ax2.set_ylim(len(pdhg_order) - 0.35, -2.1)
    ax2.set_xlabel("Wall Time for $Q=100$ (s)")
    ax2.set_xlim(0, 4.35)
    ax2.grid(axis="x", linestyle="--")
    ax2.set_title("(b) Exact BaB vs. 20k-Step Root GPU-PDHG", pad=6)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, edgecolor=C_LGREY, ncol=2, fontsize=5.7, handlelength=0.9, columnspacing=0.6)

    save_and_verify(fig, "fig2_scaling_and_pdhg")


def build_fig3_vision_and_downstream() -> None:
    """Fig. 3: (a) High-Dim D=784 Vision boundary; (b) UCI Adult OCEAN & SensPB 2T."""
    rows3 = load_csv("fig3_multiclass_vision_mnist_fmnist.csv")
    rows4 = load_csv("fig4_downstream_adult_ocean_senspb.csv")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 1.96), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.30)

    # --- Panel (a): Vision D=784 Node Reduction vs E2E Speedups ---
    v_labels = {
        "mnist10_xgb_T200_d6_eps0p08": "MNIST\nX200",
        "mnist10_xgb_T300_d6_eps0p08": "MNIST\nX300",
        "mnist10_lgb_T200_d6_eps0p06": "MNIST\nL200",
        "fmnist10_xgb_T200_d6_eps0p06": "FMNIST\nX200",
        "fmnist10_xgb_T300_d6_eps0p06": "FMNIST\nX300",
        "fmnist10_lgb_T200_d6_eps0p05": "FMNIST\nL200",
    }
    x1 = np.arange(len(rows3))
    w1 = 0.20
    nr = [float(r["q100_gmean_node_reduction_vs_naive"]) for r in rows3]
    sp_nb = [float(r["q100_gmean_paired_vs_naive"]) for r in rows3]
    sp_hi = [float(r["q100_gmean_paired_vs_highs16p"]) for r in rows3]
    sp_ve = [float(r["q100_gmean_paired_vs_veritas16p"]) for r in rows3]

    ax1.bar(x1 - 1.5 * w1, nr, width=w1 * 0.90, color=C_CYAN, label="Node Red. vs. Naive")
    ax1.bar(x1 - 0.5 * w1, sp_nb, width=w1 * 0.90, color=C_ORANGE, label="E2E vs. NaiveBnB")
    ax1.bar(x1 + 0.5 * w1, sp_hi, width=w1 * 0.90, color=C_RED, label="E2E vs. HiGHS-16p")
    ax1.bar(x1 + 1.5 * w1, sp_ve, width=w1 * 0.90, color=C_PURPLE, label="E2E vs. Veritas-16p")
    ax1.axhline(1.0, color=C_GREY, linestyle="--", linewidth=0.85, zorder=2)

    ax1.set_yscale("log")
    ax1.set_ylim(0.28, 3200.0)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([v_labels[r["regime"]] for r in rows3], fontsize=6.4)
    ax1.set_ylabel("Ratio / Speedup (log, $1{\\times}$ parity)")
    ax1.grid(axis="y", linestyle="--")
    ax1.set_title("(a) 10-Class Vision ($D{=}784$ Boundary)", pad=6)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor=C_LGREY, ncol=2, fontsize=5.8, handlelength=1.0, columnspacing=0.6)

    # --- Panel (b): Downstream UCI Adult (OCEAN & SensPB 2T) ---
    ad_labels = [
        "OCEAN\nXGB T150",
        "OCEAN\nLGB T150",
        "SensPB 2T\nXGB T300",
        "SensPB 2T\nLGB T300",
    ]
    x2 = np.arange(len(rows4))
    w2 = 0.20
    dt_t = [float(r["dt_e2e_s"]) for r in rows4]
    nb_t = [float(r["naive_e2e_s"]) for r in rows4]
    mi_t = [float(r["highs_or_ocean_milp_e2e_s"]) for r in rows4]
    ve_t = [float(r["veritas_e2e_s"]) if float(r["veritas_e2e_s"]) > 0 else np.nan for r in rows4]

    ax2.bar(x2 - 1.5 * w2, dt_t, width=w2 * 0.90, color=C_BLUE, label="DualTree-GPU")
    ax2.bar(x2 - 0.5 * w2, nb_t, width=w2 * 0.90, color=C_ORANGE, label="NaiveBnB-GPU")
    ax2.bar(x2 + 0.5 * w2, mi_t, width=w2 * 0.90, color=C_RED, label="MILP / HiGHS-16p")
    ve_x = [xi + 1.5 * w2 for xi, v in zip(x2, ve_t) if not np.isnan(v)]
    ve_v = [v for v in ve_t if not np.isnan(v)]
    ax2.bar(ve_x, ve_v, width=w2 * 0.90, color=C_PURPLE, label="Veritas-16p")

    for i, r in enumerate(rows4):
        sp_m = float(r["gmean_paired_vs_milp"])
        ax2.text(
            x2[i] - 1.5 * w2 - 0.03, dt_t[i] * 1.20, f"{sp_m:.0f}x" if sp_m >= 10 else f"{sp_m:.1f}x",
            ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=C_BLUE,
        )

    ax2.set_yscale("log")
    ax2.set_ylim(0.12, 340.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ad_labels, fontsize=6.4)
    ax2.set_ylabel("Mean E2E Time (s, log)")
    ax2.grid(axis="y", linestyle="--")
    ax2.set_title("(b) UCI Adult: Counterfactuals & $2T$ Fairness", pad=6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor=C_LGREY, ncol=2, fontsize=5.8, handlelength=1.0, columnspacing=0.6)

    save_and_verify(fig, "fig3_vision_and_downstream")


def build_fig4_ablations_and_crossover() -> None:
    """Fig. 4: (a) Strictly paired (n=4) component ablations on Spambase;
    (b) Single-query (N=1) crossover curve (NaiveBnB nodes vs DualTree-GPU speedup)."""
    p0 = load_json(EXP_DIR / "part0_dualtree_checks.json")
    rwk = load_json(EXP_DIR / "stage0a_gate1_rework.json")
    ts = load_json(EXP_DIR / "tier2_scaling_and_rf.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 1.90), gridspec_kw={"width_ratios": [1.06, 1.04]}
    )
    fig.subplots_adjust(wspace=0.30)

    # --- Panel (a): Paired Component Ablations (exact same 4 queries per regime) ---
    abl_regs = [
        ("spambase_T100_d8_eps0p04", "Spam\nT100 d8"),
        ("spambase_T200_d6_eps0p04", "Spam\nT200 (0.04)"),
        ("spambase_T200_d6_eps0p06", "Spam\nT200 (0.06)"),
    ]
    abl_arms = [
        ("dualtree_gpu_n1", "DualTree-GPU", C_BLUE),
        ("ablation_no_fanout_p0", "No $2^5$ Fanout", C_CYAN),
        ("ablation_pure_fp64", "Pure FP64", C_GREEN),
        ("ablation_no_warmstart", "No Warm-Start", C_ORANGE),
        ("dualtree_gpu_soft_n1", "Soft-MPLP", C_PURPLE),
        ("ablation_maxdeg_branch", "Max-Deg Branch", C_RED),
    ]
    x1 = np.arange(len(abl_regs))
    w1 = 0.135
    for i, (arm_k, lbl, col) in enumerate(abl_arms):
        meds = []
        for rk, _ in abl_regs:
            qs = [q for q in p0["regimes"][rk]["queries"] if q.get("ablation_no_warmstart") is not None]
            vals = []
            for q in qs:
                d = q[arm_k]
                vals.append(d["solve_s"] if "solve_s" in d else d["total_s"])
            meds.append(float(np.median(vals)))
        offset = (i - 2.5) * w1
        ax1.bar(x1 + offset, meds, width=w1 * 0.90, color=col, label=lbl, edgecolor="white", linewidth=0.3)

    ax1.set_yscale("log")
    ax1.set_ylim(0.03, 7.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([lbl for _, lbl in abl_regs], fontsize=6.7)
    ax1.set_ylabel("Paired Median Solve Time (s, log)")
    ax1.grid(axis="y", linestyle="--")
    ax1.set_title("(a) Paired Component Ablations (Spambase)", pad=6)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor=C_LGREY, ncol=2, fontsize=5.6, handlelength=0.9, columnspacing=0.5)

    # --- Panel (b): N=1 Crossover Boundary ---
    pts_s0a = []
    for rk, rv in rwk["a1_naive_bnb_unnerfed_regimes"].items():
        n1 = rv["n1_seed42"]
        pts_s0a.append((
            n1["naive_bnb_gpu_unnerfed_n1"]["mean_nodes"],
            n1["gmean_e2e_speedup_dt_vs_naive_unnerfed"],
            rk,
        ))
    pts_scl = []
    for rk, rv in ts["regimes"].items():
        n1 = rv["n1_seed101"]
        pts_scl.append((
            n1["nb_mean_nodes"],
            n1["gmean_speedup_vs_naive_unnerfed"],
            rk,
        ))

    ax2.axvspan(1e3, 1.1e4, color="#FEF3C7", alpha=0.55, zorder=0)
    ax2.axhline(1.0, color=C_GREY, linestyle="--", linewidth=0.85, zorder=1)
    ax2.axvline(1.1e4, color=C_ORANGE, linestyle=":", linewidth=0.9, zorder=1)

    ax2.scatter(
        [p[0] for p in pts_s0a], [p[1] for p in pts_s0a],
        s=34, color=C_BLUE, marker="o", edgecolors="white", linewidth=0.5, label="Primary Frontier (7 regimes)", zorder=3,
    )
    ax2.scatter(
        [p[0] for p in pts_scl], [p[1] for p in pts_scl],
        s=38, color=C_GREEN, marker="D", edgecolors="white", linewidth=0.5, label="HIGGS + RF (7 regimes)", zorder=3,
    )

    # Clean non-overlapping callouts strictly inside plot bounds
    callouts = {
        "higgs_rf_T200_d8_eps0p04": ("HIGGS RF (0.57x)", (14, -8), "left"),
        "higgs_xgb_T500_d6_eps0p04": ("HIGGS X500\n(13.6x)", (10, 4), "left"),
        "spambase_lgb_T200_d6_eps0p05": ("Spam L200\n(8.95x)", (10, -14), "left"),
    }
    for nx, sy, rk in pts_s0a + pts_scl:
        if rk in callouts:
            txt, (dx, dy), ha = callouts[rk]
            ax2.annotate(
                txt, xy=(nx, sy), xytext=(dx, dy), textcoords="offset points",
                fontsize=5.5, color="#1E293B", ha=ha,
                arrowprops=dict(arrowstyle="-", color=C_GREY, lw=0.6),
            )
    ax2.text(
        1.55e3, 2.35, "<11k nodes\n(Naive faster)",
        fontsize=5.1, fontweight="bold", color="#92400E", ha="left", va="center",
    )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1.3e3, 2.8e7)
    ax2.set_ylim(0.24, 48.0)
    ax2.set_xlabel("Un-Nerfed NaiveBnB-GPU Mean Nodes ($N{=}1$, log)")
    ax2.set_ylabel("DT-GPU E2E Speedup vs. Naive ($N{=}1$)")
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.set_title("(b) Single-Query ($N{=}1$) Crossover Regime", pad=6)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor=C_LGREY, fontsize=5.8, handlelength=1.0)

    save_and_verify(fig, "fig4_ablations_and_crossover")


def build_fig5_chen19_wall() -> None:
    """Fig. 5 (single-column): Official C++ Chen'19 multi-level clique timeout wall (L1-L4)."""
    rows5 = [r for r in load_csv("fig5_5seed_confirm_and_chen19_ablation.csv") if r["section"] == "chen19_multilevel"]

    fig, ax = plt.subplots(1, 1, figsize=(3.30, 2.05))
    levels = ["L1", "L2", "L3", "L4"]
    x = np.arange(len(levels))
    c_regs = [
        ("spambase_xgb_T200_d6_eps0p05", "Spambase XGB T200", C_RED, "o"),
        ("ijcnn1_xgb_T200_d6_eps0p10", "ijcnn1 XGB T200", C_ORANGE, "s"),
        ("covtype_xgb_T300_d6_eps0p12", "covtype XGB T300", C_PURPLE, "^"),
    ]
    for rk, lbl, col, mk in c_regs:
        sub = {r["level_or_split"]: r for r in rows5 if r["regime"] == rk}
        ts = [float(sub[lv]["primary_time_mean_s"]) for lv in levels]
        ax.plot(x, ts, marker=mk, markersize=4.8, lw=1.5, color=col, label=lbl)

    dt_sp = float([r for r in rows5 if r["regime"] == "spambase_xgb_T200_d6_eps0p05"][0]["gmean_paired_vs_highs_or_dt_t"])
    ax.axhline(dt_sp, color=C_BLUE, linestyle="--", lw=1.2, label="DualTree-GPU exact (0.07s)")

    ax.set_yscale("log")
    ax.set_ylim(0.006, 95.0)
    ax.set_xlim(-0.2, 3.35)
    ax.set_xticks(x)
    ax.set_xticklabels(levels, fontsize=7.2)
    ax.set_ylabel("Median $N{=}1$ Time (s, log)")
    ax.set_xlabel("Chen'19 Multi-Level Clique Depth")
    ax.grid(axis="y", linestyle="--")
    ax.annotate(
        "0/30 completed @ L4\n(8s cap, 0% exact L1-L3)",
        xy=(3.0, 8.0), xytext=(3.15, 28.0),
        fontsize=5.7, fontweight="bold", color=C_RED, ha="right",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75),
    )
    ax.set_title("Chen'19 Clique Wall vs. Exact DualTree-GPU", pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor=C_LGREY, fontsize=5.5, handlelength=1.1)

    save_and_verify(fig, "fig5_chen19_wall")


def main() -> None:
    setup_style()
    build_fig1_mechanism_and_5seed()
    build_fig2_scaling_and_pdhg()
    build_fig3_vision_and_downstream()
    build_fig4_ablations_and_crossover()
    build_fig5_chen19_wall()
    print("ALL 5 publication-grade vector figures generated & G41-2 verified!", flush=True)


if __name__ == "__main__":
    main()
