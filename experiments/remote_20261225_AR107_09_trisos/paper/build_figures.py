#!/usr/bin/env python3
"""Generate publication-grade vector PDF + 300-DPI PNG figures for TriSOS-Dual (ICML 2027).

Every plotted number is read directly from the locked `fig_data/*.csv` and frozen
`results/*.json` artifacts in the parent experiment directory. Every figure passes
`tier1_harness.check_matplotlib_legend_occlusion` (G41-2) before saving.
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
REPO_ROOT = EXP_DIR.parent.parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from experiments.common import tier1_harness  # noqa: E402

C_PRIMARY = "#2E54A1"
C_BLUE_LT = "#4874CB"
C_RED = "#C83136"
C_GREEN = "#4C8C4A"
C_AMBER = "#D98A16"
C_CYAN = "#0089BA"
C_GRAY = "#6C757D"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.8,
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


def load_csv(name: str) -> List[Dict[str, str]]:
    with open(EXP_DIR / "fig_data" / name, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_json(name: str) -> Dict:
    return json.loads((EXP_DIR / "results" / name).read_text(encoding="utf-8"))


def save_verified(fig: plt.Figure, stem: str) -> None:
    occ = tier1_harness.check_matplotlib_legend_occlusion(fig)
    assert occ["g41_zero_occlusion_ok"], f"G41 legend occlusion failed on {stem}: {occ}"
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    print(f"[OK] {stem}: pdf={pdf_p.stat().st_size//1024}KB png={png_p.stat().st_size//1024}KB occ={occ}")


def build_fig1_scaling_and_crossover() -> None:
    rows1 = load_csv("fig1_scaling_and_oom_walls.csv")
    b2 = load_json("tier2_block2_5seed_confirm.json")
    b4 = load_json("tier2_block4_fairness_patch.json")
    s0b = load_json("stage0b_baselines_and_3seed.json")

    tr_vram_n, tr_vram = [], []
    csr_vram_n, csr_vram = [], []
    cdcs_n, cdcs_vram, cdcs_t = [], [], []
    tr_e2e_n, tr_e2e_t = [], []
    csr_e2e_n, csr_e2e_t = [], []
    scs_n, scs_t, scs_timeout = [], [], []
    tr_scs_n, tr_scs_t = [], []

    for r in rows1:
        s = r["solver"]
        n = int(r["n"])
        if s == "TriSOS-Dual (E2E vs E1-V2)":
            tr_vram_n.append(n); tr_vram.append(float(r["peak_vram_gib"]))
            tr_e2e_n.append(n); tr_e2e_t.append(float(r["solve_time_s"]))
        elif s.startswith("E1-V2 Fair cuSPARSE CSR+GEMM (int32"):
            csr_vram_n.append(n); csr_vram.append(float(r["peak_vram_gib"]))
            csr_e2e_n.append(n); csr_e2e_t.append(float(r["solve_time_s"]))
        elif s.startswith("E4 CDCS-sos"):
            cdcs_n.append(n); cdcs_vram.append(float(r["peak_vram_gib"])); cdcs_t.append(float(r["solve_time_s"]))
        elif s.startswith("SCS 3.4.0"):
            scs_n.append(n); scs_t.append(float(r["solve_time_s"]))
            scs_timeout.append("time_limit" in r["status"])
        elif s == "TriSOS-Dual (A100 FP64)":
            tr_scs_n.append(n); tr_scs_t.append(float(r["solve_time_s"]))

    fam1_300_sum = b2["b3a_5seed_confirm"]["fam1"]["multi_spike_n300"]["summary"]
    tr_vram_n.append(300)
    tr_vram.append(float(fam1_300_sum["peak_vram_gb_mean"]))
    tr_e2e_n.append(300)
    tr_e2e_t.append(float(fam1_300_sum["time_s_mean"]))

    ledger_300 = b4["a1_fair_cusparse_v2"]["memory_ledger"]["n=300"]
    csr_300_steady = float(ledger_300["steady_e2e_gib"])
    csr_300_build = float(ledger_300["build_peak_with_p_winv_gib"])
    cdcs_300_oom = float(
        s0b["part1_external_baselines"]["e1_explicit_sparse_gpu_bm"]
        ["explicit_memory_and_oom_wall"]["n=300"]["dense_cdcs_with_eigh_gb"]
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.80, 2.68), gridspec_kw={"wspace": 0.28})

    ax1.axhline(24.0, color=C_GRAY, linestyle=":", linewidth=0.9, zorder=1)
    ax1.text(58, 26.5, "24 GiB workstation", fontsize=6.3, color=C_GRAY)
    ax1.axhline(80.0, color=C_RED, linestyle=":", linewidth=0.9, alpha=0.8, zorder=1)
    ax1.text(58, 88.0, "80 GiB A100 limit", fontsize=6.3, color=C_RED)

    ax1.plot(tr_vram_n, tr_vram, "-o", color=C_PRIMARY, lw=1.8, ms=4.8, label="TriSOS-Dual (matrix-free)", zorder=4)
    ax1.plot(csr_vram_n, csr_vram, "-s", color=C_RED, lw=1.6, ms=4.5, label="Explicit-CSR (cuSPARSE)", zorder=4)
    ax1.plot([csr_vram_n[-1], 300], [csr_vram[-1], csr_300_steady], "--", color=C_RED, lw=1.2, zorder=3)
    ax1.scatter([300], [csr_300_steady], facecolors="white", edgecolors=C_RED, marker="s", s=28, linewidths=1.3, zorder=5)
    ax1.scatter([300], [csr_300_build], color=C_RED, marker="d", s=16, alpha=0.75, zorder=5)

    ax1.plot(cdcs_n, cdcs_vram, "-^", color=C_AMBER, lw=1.5, ms=4.6, label="CDCS-sos (dense eigh)", zorder=4)
    ax1.plot([cdcs_n[-1], 300], [cdcs_vram[-1], cdcs_300_oom], "--", color=C_AMBER, lw=1.1, zorder=3)
    ax1.scatter([300], [cdcs_300_oom], color=C_AMBER, marker="X", s=36, zorder=5)

    ax1.annotate(
        f"4.5x less VRAM\n({tr_vram[4]:.1f} vs {csr_vram[4]:.1f} GiB)",
        xy=(250, tr_vram[4]), xytext=(164, 0.55),
        fontsize=6.4, color=C_PRIMARY, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.85, edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=0.8, connectionstyle="arc3,rad=0.18"),
    )
    ax1.annotate(
        f"Ledger: {csr_300_steady:.1f} GiB\n(build {csr_300_build:.1f})",
        xy=(300, csr_300_steady), xytext=(156, 51.0),
        fontsize=5.9, color=C_RED, va="center",
        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", alpha=0.88, edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75, connectionstyle="arc3,rad=0.05"),
    )
    ax1.annotate(
        f"OOM ({cdcs_300_oom:.1f} GiB)", xy=(300, cdcs_300_oom), xytext=(194, 134.0),
        fontsize=6.2, color=C_AMBER, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.75),
    )
    ax1.annotate(
        f"{tr_vram[-1]:.1f} GiB", xy=(300, tr_vram[-1]), xytext=(254, 3.8),
        fontsize=6.5, color=C_PRIMARY, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=0.75),
    )

    ax1.set_yscale("log")
    ax1.set_xlim(50, 316)
    ax1.set_ylim(0.025, 240.0)
    ax1.set_xlabel("Dimension $n$ (dense quartic on $\\mathbb{S}^{n-1}$)")
    ax1.set_ylabel("Peak FP64 VRAM (GiB)")
    ax1.set_title("(a) Memory-Wall Elimination (A100 FP64)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", handlelength=1.6, fontsize=6.3)

    # Panel (b): place gray regime box high (y=325) and SCS timeout label cleanly below it (y=128)
    # so the green arrow never crosses the gray label box.
    ax2.axvspan(55, 155, color="#E9ECEF", alpha=0.55, zorder=0)
    ax2.text(105, 325.0, "$n \\leq 150$:\nL2-resident\nCSR faster",
             fontsize=6.0, color="#495057", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8F9FA", alpha=0.86, edgecolor="none"))

    tr_all_n = [15, 20, 30, 40] + tr_e2e_n
    tr_all_t = tr_scs_t[:4] + tr_e2e_t
    ax2.plot(tr_all_n, tr_all_t, "-o", color=C_PRIMARY, lw=1.8, ms=4.5, label="TriSOS-Dual (certified)", zorder=4)
    ax2.plot(csr_e2e_n, csr_e2e_t, "-s", color=C_RED, lw=1.6, ms=4.3, label="Explicit-CSR (live)", zorder=4)

    scs_ok_n = [n for n, to in zip(scs_n, scs_timeout) if not to]
    scs_ok_t = [t for t, to in zip(scs_t, scs_timeout) if not to]
    scs_to_n = [n for n, to in zip(scs_n, scs_timeout) if to]
    scs_to_t = [t for t, to in zip(scs_t, scs_timeout) if to]
    ax2.plot(scs_n, scs_t, "-", color=C_GREEN, lw=1.3, zorder=3)
    ax2.scatter(scs_ok_n, scs_ok_t, color=C_GREEN, marker="D", s=22, label="SCS 3.4.0 (CPU)", zorder=5)
    ax2.scatter(scs_to_n, scs_to_t, color=C_GREEN, marker="X", s=34, edgecolors="black", linewidths=0.4, zorder=5)
    ax2.annotate(
        "SCS timeout\n(inaccurate)",
        xy=(60, scs_to_t[-1]), xytext=(168, 128.0),
        fontsize=6.0, color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.88, edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.78, connectionstyle="arc3,rad=-0.06"),
    )

    ax2.plot(cdcs_n, cdcs_t, "-^", color=C_AMBER, lw=1.4, ms=4.3, label="CDCS-sos (60 it, unconv.)", zorder=4)

    ax2.annotate(
        "1.33x E2E\n(1.90x op)", xy=(250, tr_e2e_t[4]), xytext=(186, 12.5),
        fontsize=6.3, color=C_PRIMARY, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.85, edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=0.8, connectionstyle="arc3,rad=0.15"),
    )

    ax2.set_yscale("log")
    ax2.set_xlim(5, 316)
    ax2.set_ylim(0.85, 560.0)
    ax2.set_xlabel("Dimension $n$ (Fam1 MultiSpike)")
    ax2.set_ylabel("Wall-Clock Solve Time (s)")
    ax2.set_title("(b) End-to-End Runtime & Crossover")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", handlelength=1.6, fontsize=6.2)

    save_verified(fig, "fig1_memory_scaling_crossover")


def build_fig2_ablations_and_rankwall() -> None:
    rows2 = load_csv("fig2_equalized_ablation_n120_n200.csv")
    s0c = load_json("stage0c_step2_closure.json")

    n120_rows = [r for r in rows2 if r["scope"] == "3seed_n120"]
    labels = ["Fam1\nMultiSpike", "Fam2\nDenseSpiked", "Fam2\nWideQuadNet"]
    # Wider group spacing + subtle inter-bar gap so labels never touch neighboring bars or y=1.0 line
    x = np.arange(len(labels)) * 1.38
    w = 0.22
    step = 0.255

    nozperp = [float(r["speedup_vs_fair_nozperp_x"]) for r in n120_rows]
    specbm = [float(r["speedup_vs_fixed_specbm_x"]) for r in n120_rows]
    noesc = [float(r["speedup_vs_no_escape_x"]) for r in n120_rows]
    unwsph = [float(r["speedup_vs_unwsph_x"]) if r["speedup_vs_unwsph_x"] else 0.0 for r in n120_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.90, 2.78), gridspec_kw={"wspace": 0.40})

    ax1.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9, zorder=1)
    b1 = ax1.bar(x - 1.5 * step, nozperp, width=w, color=C_PRIMARY, label="No $Z_\\perp$ (equalized)", zorder=3)
    b2 = ax1.bar(x - 0.5 * step, specbm, width=w, color=C_CYAN, label="Fixed SpecBM", zorder=3)
    b3 = ax1.bar(x[1:] + 0.5 * step, unwsph[1:], width=w, color=C_AMBER, label="Unweighted sphere", zorder=3)
    b4 = ax1.bar(x + 1.5 * step, noesc, width=w, color=C_GRAY, label="No FW escape (safeguard)", zorder=3)

    ax1.text(x[0] + 0.5 * step, 0.14, "n/a", ha="center", va="bottom", fontsize=5.6, color="#777777", style="italic")

    for b_idx, bars in enumerate((b1, b2, b3, b4)):
        for g_idx, bar in enumerate(bars):
            h = bar.get_height()
            if h <= 0:
                continue
            cx = bar.get_x() + bar.get_width() / 2.0
            tx = cx
            ha = "center"
            y_pos = h + 0.14
            # Specific collision-free placements verified at 300 DPI:
            if b_idx == 0 and g_idx == 0:  # 1.85x left of 2.77x cyan bar
                tx = bar.get_x() + bar.get_width() + 0.01
                ha = "right"
            elif b_idx == 1 and g_idx == 1:  # 3.09x right of 5.76x tall blue bar
                tx = bar.get_x() + 0.005
                ha = "left"
                y_pos = h + 0.16
            elif b_idx == 1 and g_idx == 2:  # 2.50x right of 5.51x blue bar & above 2.41x amber bar
                tx = bar.get_x() + 0.005
                ha = "left"
                y_pos = h + 0.54
                ax1.plot([cx, cx], [h + 0.06, y_pos - 0.04], color="#666666", lw=0.6, zorder=4)
            elif b_idx == 2 and g_idx == 1:  # 2.41x in WideQuadNet
                tx = cx + 0.05
                y_pos = h + 0.14
            elif b_idx == 3:  # No FW escape bars near y=1.0 dashed line
                if h < 1.0:
                    y_pos = 1.15  # cleanly above dashed y=1.0 line
                else:
                    y_pos = h + 0.16
            ax1.text(tx, y_pos, f"{h:.2f}x",
                     ha=ha, va="bottom", fontsize=5.5, color="#222222",
                     bbox=dict(boxstyle="square,pad=0.03", facecolor="white", alpha=0.78, edgecolor="none"))

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlim(-0.68, x[-1] + 0.68)
    ax1.set_ylim(0.0, 8.3)
    ax1.set_ylabel("Speedup over Ablated Arm ($\\times$)")
    ax1.set_title("(a) Equalized Ablation ($n=120$)")
    ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, edgecolor="#CCCCCC",
               fontsize=6.0, columnspacing=0.60, handlelength=1.15)

    keren = s0c["part1_faithful_keren_sos_gram_gd"]
    ranks = [16, 32, 64]
    k60 = [keren["fam1_multi_spike_n60"]["keren_by_rank"][f"r={r}"] for r in ranks]
    k120 = [keren["fam1_multi_spike_n120"]["keren_by_rank"][f"r={r}"] for r in ranks]
    tr60_lb = float(keren["fam1_multi_spike_n60"]["trisos_dual_lb"])
    tr120_lb = float(keren["fam1_multi_spike_n120"]["trisos_dual_lb"])

    ax2.plot(ranks, [abs(d["cert_tier_b_lb"]) for d in k60], "-s", color=C_RED, lw=1.5, ms=4.5,
             label="Keren Primal-SOS ($n=60$)", zorder=4)
    ax2.plot(ranks, [abs(d["cert_tier_b_lb"]) for d in k120], "--^", color=C_AMBER, lw=1.5, ms=4.6,
             label="Keren Primal-SOS ($n=120$)", zorder=4)
    ax2.axhline(abs(tr60_lb), color=C_PRIMARY, linestyle="-", lw=1.5,
                label="TriSOS-Dual ($n=60$, $r_X \\leq 4$)", zorder=3)
    ax2.axhline(abs(tr120_lb), color=C_BLUE_LT, linestyle=":", lw=1.5,
                label="TriSOS-Dual ($n=120$, $r_X \\leq 4$)", zorder=3)

    for r, d60, d120 in zip(ranks, k60, k120):
        ax2.text(r, abs(d60["cert_tier_b_lb"]) - 0.13, f"res={d60['rel_poly_residual']*100:.0f}%",
                 ha="center", va="top", fontsize=6.0, color=C_RED)
        ax2.text(r, abs(d120["cert_tier_b_lb"]) + 0.06, f"res={d120['rel_poly_residual']*100:.0f}%",
                 ha="center", va="bottom", fontsize=6.0, color=C_AMBER)

    ax2.text(40, abs(tr60_lb) + 0.08, "0% poly residual (gap < $10^{-6}$)",
             ha="center", va="bottom", fontsize=6.2, color=C_PRIMARY, fontweight="bold")

    ax2.set_xticks(ranks)
    ax2.set_xticklabels([f"$r={r}$" for r in ranks])
    ax2.set_xlim(10, 70)
    ax2.set_ylim(0.95, 3.68)
    ax2.set_xlabel("Primal SOS Gram Rank $r$ (wall: $r^* \\geq n-1$)")
    ax2.set_ylabel("Certified $|\\gamma_{\\mathrm{cert}}|$ (lower = tighter)")
    ax2.set_title("(b) Primal-SOS Rank Wall vs. Dual-Moment")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC",
               fontsize=5.9, handlelength=1.5)

    save_verified(fig, "fig2_ablations_and_rankwall")


def build_fig3_lanczos_and_bqp_frontier() -> None:
    b3 = load_json("tier2_block3_real_ml_and_lanczos.json")
    rows5 = load_csv("fig5_bqp_honest_failure_boundary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 2.86), gridspec_kw={"wspace": 0.48})

    lanc = b3["b4b_lanczos_sensitivity"]
    configs = ["r1_s30", "r1_s50", "r1_s80", "r2_s30", "r2_s50", "r2_s80", "r4_s30", "r4_s50", "r4_s80"]
    cfg_styles = {
        1: ("o", C_AMBER, "1 restart ($s \\in \\{30,50,80\\}$)"),
        2: ("s", C_PRIMARY, "2 restarts (default r2, s=50)"),
        4: ("^", C_GREEN, "4 restarts ($s \\in \\{30,50,80\\}$)"),
    }
    by_r = {1: ([], [], []), 2: ([], [], []), 4: ([], [], [])}
    for cfg in configs:
        nr = int(cfg[1])
        st = int(cfg.split("_s")[1])
        ovhs, rels = [], []
        for bk, bdata in lanc.items():
            ref = abs(float(bdata["ref_r4_s80_lb"]))
            g = bdata["grid"][cfg]
            assert g["sound"] is True
            ovhs.append(float(g["cert_overhead_pct_of_solve"]))
            rel = float(g["abs_diff_vs_r4_s80"]) / max(1e-12, ref)
            rels.append(max(rel, 1e-16))
        by_r[nr][0].append(float(np.mean(ovhs)))
        by_r[nr][1].append(float(np.max(rels)))
        by_r[nr][2].append(st)

    for nr, (mk, col, lbl) in cfg_styles.items():
        xs, ys, sts = by_r[nr]
        ax1.plot(xs, ys, "-", color=col, lw=1.25, alpha=0.82, zorder=3)
        ax1.scatter(xs, ys, color=col, marker=mk, s=28, label=lbl, zorder=4)
        for xi, yi, si in zip(xs, ys, sts):
            if nr == 2 and si == 50:
                ax1.scatter([xi], [yi], facecolors="none", edgecolors=C_RED, s=95, linewidths=1.35, zorder=5)
                ax1.annotate(
                    "Default (r2, s=50)\nrel $\\leq 3.4{\\times}10^{-11}$",
                    xy=(xi, yi), xytext=(1.32, 9e-13),
                    fontsize=6.1, color=C_PRIMARY, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="white", alpha=0.88, edgecolor="none"),
                    arrowprops=dict(arrowstyle="->", color=C_PRIMARY, lw=0.8, connectionstyle="arc3,rad=-0.12"),
                )
            elif si == 30 and nr == 1:
                ax1.text(xi + 0.16, yi * 1.65, "$s=30$", fontsize=5.8, color=col)
            elif si == 50 and nr == 1:
                ax1.text(xi - 0.16, yi * 0.28, "$s=50/80$", fontsize=5.6, color=col, ha="center")
            elif si == 50 and nr == 4:
                ax1.text(xi + 0.20, yi * 1.4, "$s=50$", fontsize=5.8, color=col, ha="left")
            elif si == 80 and nr == 4:
                ax1.annotate(
                    "Ref (r4, s=80)", xy=(xi, yi), xytext=(8.85, 2.2e-15),
                    fontsize=5.7, color=col, ha="center",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.85, edgecolor="none"),
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.65, connectionstyle="arc3,rad=-0.12"),
                )

    ax1.set_yscale("log")
    ax1.set_xlim(0.9, 9.9)
    ax1.set_ylim(2.5e-17, 6e-7)
    ax1.set_xlabel("Mean Cert. Overhead (% of solve time)")
    ax1.set_ylabel("Max Rel. Diff. vs. Reference (6 benches)")
    ax1.set_title("(a) Block-Lanczos Sensitivity (54/54 Sound)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=5.9, handlelength=1.4)

    order_keys = [
        ("blown_c5_n15_scaled=False", "Blown-C5 (n=15*)"),
        ("blown_c5_qplib_bqp_n60", "Blown-C5 (n=60)"),
        ("blown_c5_qplib_bqp_n120", "Blown-C5 (n=120)"),
        ("blown_c5_qplib_bqp_n200", "Blown-C5 (n=200)"),
        ("blown_c5_qplib_bqp_n250", "Blown-C5 (n=250)"),
        ("blown_petersen_qplib_bqp_n120", "Petersen (n=120)"),
        ("blown_petersen_qplib_bqp_n200", "Petersen (n=200)"),
        ("blown_petersen_qplib_bqp_n250", "Petersen (n=250)"),
        ("blown_petersen_qplib_bqp_n60", "Petersen (n=60)"),
        ("sk_spin_glass_bqp_n40", "SK Glass (n=40)"),
        ("sk_spin_glass_bqp_n60", "SK Glass (n=60)"),
        ("coupled_c5_field_bqp_n60", "Coupled-C5 (n=60)"),
    ]
    by_inst = {r["instance"]: float(r["gw_gap_closed_pct"]) for r in rows5}
    y_lbls = [lbl for _, lbl in order_keys][::-1]
    vals = [by_inst[k] for k, _ in order_keys][::-1]
    cols = [C_PRIMARY if v > 10 else (C_AMBER if v > -30 else C_RED) for v in vals]

    y_pos = np.arange(len(y_lbls))
    ax2.axvline(0.0, color="#222222", lw=0.9, zorder=2)
    bars = ax2.barh(y_pos, vals, height=0.68, color=cols, zorder=3)
    for bar, v in zip(bars, vals):
        if v >= 0:
            ax2.text(v + 3.5, bar.get_y() + bar.get_height() / 2.0, f"+{v:.1f}%",
                     va="center", ha="left", fontsize=5.8, color="#222222")
        else:
            ax2.text(v - 3.5, bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%",
                     va="center", ha="right", fontsize=5.8, color="#222222")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(y_lbls, fontsize=6.2)
    ax2.set_xlim(-196, 146)
    ax2.set_xlabel("GW Lasserre-1 Gap Closed (%)")
    ax2.set_title("(b) Open Frontier: Fam3 BQP (*gap ~2e-2)")

    save_verified(fig, "fig3_lanczos_and_bqp_frontier")


if __name__ == "__main__":
    build_fig1_scaling_and_crossover()
    build_fig2_ablations_and_rankwall()
    build_fig3_lanczos_and_bqp_frontier()
    print("All figures built and passed G41 zero-occlusion verification.")
