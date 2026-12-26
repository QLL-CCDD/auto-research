#!/usr/bin/env python3
"""
Generate all publication-grade vector figures (.pdf + 300-DPI .png) for AR107-06 (TropMET)
directly from locked fig_data/*.csv and frozen raw JSONs.
Enforces BOTH G41-2 tier1_harness legend occlusion AND strict pixel-bbox collision checks
for ax.lines vertices, x-tick labels, x-axis labels, annotations, and y-label vs title.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np

FIG_DIR = Path(__file__).resolve().parent
PAPER_DIR = FIG_DIR.parent
EXP_DIR = PAPER_DIR.parent
REPO_ROOT = EXP_DIR.parent.parent
RES_DIR = EXP_DIR / "results"
DATA_DIR = RES_DIR / "fig_data"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from experiments.common import tier1_harness  # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1F4E79"
C_BLUE = "#4874CB"
C_CYAN = "#009E73"
C_AMBER = "#E69F00"
C_RED = "#C83136"
C_SLATE = "#6C757D"


def _load_json(p: Path) -> dict:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_csv(p: Path) -> list[dict]:
    with open(p, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _bbox_overlaps(a: Bbox, b: Bbox, pad: float = 0.0) -> bool:
    return not (
        a.x1 + pad <= b.x0
        or b.x1 + pad <= a.x0
        or a.y1 + pad <= b.y0
        or b.y1 + pad <= a.y0
    )


def _strict_visual_collision_check(fig: plt.Figure, stem: str) -> dict:
    """Verify zero legend-vs-line/marker/tick/xlabel/text overlap and zero ylabel-vs-title overlap."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues: list[str] = []

    for ai, ax in enumerate(fig.axes):
        # 1. y-axis label vs title
        yl = ax.yaxis.label
        tt = ax.title
        if yl.get_text().strip() and tt.get_text().strip():
            yb = yl.get_window_extent(renderer)
            tb = tt.get_window_extent(renderer)
            if _bbox_overlaps(yb, tb, pad=1.0):
                issues.append(f"ax[{ai}] ylabel '{yl.get_text()}' overlaps title '{tt.get_text()}'")

        leg = ax.get_legend()
        if leg is None:
            continue
        lb = leg.get_window_extent(renderer)

        # 2. Legend vs ax.lines data vertices (skip horizontal/vertical axhline/axvline reference lines)
        for li, line in enumerate(ax.lines):
            xd = np.asarray(line.get_xdata(), dtype=float)
            yd = np.asarray(line.get_ydata(), dtype=float)
            if xd.size <= 2 and (np.all(xd == xd[0]) or np.all(yd == yd[0])):
                continue
            pts = ax.transData.transform(np.column_stack([xd, yd]))
            for px, py in pts:
                if (lb.x0 - 2.0) <= px <= (lb.x1 + 2.0) and (lb.y0 - 2.0) <= py <= (lb.y1 + 2.0):
                    issues.append(f"ax[{ai}] line[{li}] ('{line.get_label()}') vertex ({px:.1f},{py:.1f}) occluded by legend")

        # 3. Legend vs x-tick labels & x-axis label
        for tl in ax.get_xticklabels():
            if tl.get_text().strip():
                tb = tl.get_window_extent(renderer)
                if _bbox_overlaps(lb, tb, pad=1.0):
                    issues.append(f"ax[{ai}] legend overlaps xtick '{tl.get_text()}'")
        xl = ax.xaxis.label
        if xl.get_text().strip():
            xb = xl.get_window_extent(renderer)
            if _bbox_overlaps(lb, xb, pad=1.0):
                issues.append(f"ax[{ai}] legend overlaps xlabel '{xl.get_text()}'")

        # 4. Legend vs annotations / texts
        for ti, txt in enumerate(ax.texts):
            if txt.get_text().strip():
                tb = txt.get_window_extent(renderer)
                if _bbox_overlaps(lb, tb, pad=1.0):
                    issues.append(f"ax[{ai}] legend overlaps text[{ti}] '{txt.get_text().splitlines()[0]}'")

    assert not issues, f"Strict visual collision check FAILED for {stem}: {issues}"
    return {"strict_collision_issues": 0}


def _save_and_check(fig: plt.Figure, stem: str) -> None:
    occ = tier1_harness.check_matplotlib_legend_occlusion(fig)
    assert occ["g41_zero_occlusion_ok"], f"G41-2 legend occlusion failed for {stem}: {occ}"
    sc = _strict_visual_collision_check(fig, stem)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[OK] {stem}: pdf={pdf_path.stat().st_size/1024:.1f} KB, png300={png_path.stat().st_size/1024:.1f} KB, occ={occ}, {sc}")


def _fmt_m(val: float) -> str:
    if val >= 1e6:
        return f"{val / 1e6:.1f}M"
    if val >= 1e3:
        return f"{val / 1e3:.0f}K"
    return f"{val:.0f}"


# =============================================================================
# Figure 1: Explicit OOM Wall vs TropMET VRAM + n=16,384 Pure-Organic Convergence
# =============================================================================
def make_fig1() -> None:
    rows1 = _load_csv(DATA_DIR / "fig1_scale_vram_oom.csv")
    summary = _load_json(RES_DIR / "tier2_gate2_summary.json")
    f1j = summary["fig1_scale_vram_oom"]
    f2j = summary["fig2_organic_cclp_3seed"]

    ns = np.array([int(r["n"]) for r in rows1])
    csr64_gib = np.array([float(r["explicit_csr_fp64_gib"]) for r in rows1])
    csr32_gib = np.array([float(r["explicit_csr_fp32_gib"]) for r in rows1])

    trop_ns = np.array([2708, 4096, 8192, 16384])
    trop_vram_gib = np.array([
        f2j["Cora-CC Full (n=2708)"]["arms"]["tropmet_pdhg"]["peak_vram_mib_mean"] / 1024.0,
        f2j["20NG-CC 4k (3-seed)"]["arms"]["tropmet_pdhg_p1"]["peak_vram_mib_mean"] / 1024.0,
        f2j["20NG-CC 8k (3-seed, 20-rd polish)"]["arms"]["tropmet_pdhg_p1"]["peak_vram_mib_mean"] / 1024.0,
        f1j["n16384_organic_vs_real_cupdlpx"]["tropmet_dual_fista"]["peak_vram_mib"] / 1024.0,
    ])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.28), gridspec_kw={"width_ratios": [1.10, 1.04]})

    ax1.loglog(ns, csr64_gib, "o-", color=C_RED, lw=1.75, ms=3.8, label=r"Explicit CSR FP64 ($O(n^3)$)")
    ax1.loglog(ns, csr32_gib, "--", color=C_AMBER, lw=1.3, label=r"Explicit CSR FP32 ($O(n^3)$)")
    ax1.loglog(trop_ns, trop_vram_gib, "s-", color=C_NAVY, lw=1.85, ms=4.4, label=r"TropMET VRAM ($O(n^2)$)")
    ax1.axhline(80.0, color="#333333", ls=":", lw=1.15)
    ax1.axhspan(80.0, 4.0e6, color=C_RED, alpha=0.06, zorder=0)
    ax1.text(56, 125.0, "A100 80 GiB ceiling", fontsize=6.1, color=C_RED, fontweight="bold")

    v2k = csr64_gib[ns == 2000][0]
    ax1.annotate(
        f"n=2k: {v2k:.0f} GiB\n(OOM)",
        xy=(2000, v2k), xytext=(3900, 360.0),
        ha="left", va="center", fontsize=6.0, color=C_RED,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75),
    )
    ax1.annotate(
        f"n=16,384:\n{csr64_gib[-1]/1024.0:.1f} TiB",
        xy=(16384, csr64_gib[-1]), xytext=(25000, 2.2e5),
        ha="right", va="bottom", fontsize=6.0, color=C_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75),
    )
    ax1.annotate(
        f"n=16,384:\n{trop_vram_gib[-1]:.1f} GiB",
        xy=(16384, trop_vram_gib[-1]), xytext=(3200, 0.09),
        ha="left", va="top", fontsize=6.1, color=C_NAVY, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75),
    )
    ax1.set_xlim(48, 28000)
    ax1.set_ylim(1.5e-3, 4.0e6)
    ax1.set_xlabel("Number of Nodes $n$")
    ax1.set_ylabel("Memory Footprint (GiB)")
    ax1.set_title(r"(a) Explicit $O(n^3)$ OOM Wall vs. TropMET $O(n^2)$", pad=6)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.96, edgecolor="#CCCCCC", borderpad=0.30, fontsize=6.0, handlelength=1.7)

    g2_16 = f1j["n16384_organic_vs_real_cupdlpx"]
    b1_16 = f1j["n16384_organic_vs_paf_unprecond"]
    arms_16 = [
        ("TropMET Dual-FISTA", g2_16["tropmet_dual_fista"], C_NAVY),
        ("TropMET PDHG", g2_16["tropmet_pdhg"], C_BLUE),
        ("cuPDLPx Ruiz+PC", g2_16["cupdlpx_ruiz_pc_p1"], C_CYAN),
        ("GPU-PAF (Pierra)*", b1_16["gpu_paf_pierra"], C_AMBER),
        ("Unprecond. PDHG*", b1_16["unprecond_pdhg"], C_SLATE),
        ("cuPDLPx L2-Ruiz", g2_16["cupdlpx_l2_ruiz"], C_RED),
    ]
    y_pos = np.arange(len(arms_16))
    times = [a[1]["wall_time_s"] for a in arms_16]
    colors = [a[2] for a in arms_16]
    bars = ax2.barh(y_pos, times, height=0.58, color=colors, edgecolor="#222222", linewidth=0.5)
    for idx, (bar, (_, rec, _)) in enumerate(zip(bars, arms_16)):
        if not rec["converged"]:
            bar.set_hatch("///")
            bar.set_alpha(0.78)
        gap_str = f"{rec['rel_gap']:.1e}"
        status = "conv" if rec["converged"] else "NC"
        ax2.text(
            rec["wall_time_s"] + 2.2, y_pos[idx],
            f"{rec['wall_time_s']:.1f}s ({status}, {gap_str})",
            va="center", ha="left", fontsize=6.1,
            fontweight="bold" if idx == 0 else "normal",
            color="#111111",
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([a[0] for a in arms_16])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 178)
    ax2.set_xlabel(r"Wall-Clock Time (s)  [*hatched: NC at $10^{-4}$ gap]")
    ax2.set_title(r"(b) $n{=}16{,}384$ Organic Repair ($2.20\times 10^{12}$ Tri.)", pad=6)

    fig.tight_layout(w_pad=1.4)
    _save_and_check(fig, "fig1_oom_and_scale")


# =============================================================================
# Figure 2: Pure-Organic CC-LP Preconditioner Gaps + Certified Rounding Ratios
# =============================================================================
def make_fig2() -> None:
    summary = _load_json(RES_DIR / "tier2_gate2_summary.json")
    f2j = summary["fig2_organic_cclp_3seed"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.50), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.28, wspace=0.28)

    suites_a = [
        ("20NG\n4k", "20NG-CC 4k (3-seed)", "tropmet_pdhg_p1"),
        ("CIFAR\n4k", "CIFAR10-CC 4k (3-seed)", "tropmet_pdhg_p1"),
        ("20NG\n8k", "20NG-CC 8k (3-seed, 20-rd polish)", "tropmet_pdhg_p1"),
        ("DBLP\n4k", "DBLP-Scholar ER 4k (3-seed)", "tropmet_pdhg"),
        ("Amz-G\n4k", "Amazon-Google ER 4k (3-seed)", "tropmet_pdhg"),
        ("BSDS\n2.9k", "BSDS500 SLIC (3 images)", "tropmet_pdhg"),
    ]
    x = np.arange(len(suites_a))
    w = 0.20
    vals_trop = [f2j[k]["arms"][pref]["rel_gap_median"] for _, k, pref in suites_a]
    vals_pc = [f2j[k]["arms"]["cupdlpx_ruiz_pc_p1"]["rel_gap_median"] for _, k, _ in suites_a]
    vals_unp = [f2j[k]["arms"]["unprecond_pdhg"]["rel_gap_median"] for _, k, _ in suites_a]
    vals_l2r = [f2j[k]["arms"]["cupdlpx_l2_ruiz"]["rel_gap_median"] for _, k, _ in suites_a]

    ax1.bar(x - 1.5 * w, vals_trop, w, color=C_NAVY, label="TropMET Thm. 2 (0-PI)")
    ax1.bar(x - 0.5 * w, vals_pc, w, color=C_CYAN, label="cuPDLPx Ruiz+PC (15-PI)")
    ax1.bar(x + 0.5 * w, vals_unp, w, color=C_SLATE, label="Unprecond. PDHG")
    ax1.bar(x + 1.5 * w, vals_l2r, w, color=C_RED, label="cuPDLPx L2-Ruiz (15-PI)")
    ax1.set_yscale("log")
    ax1.set_ylim(5e-7, 3.2)
    ax1.axhline(1e-3, color="#555555", ls=":", lw=0.9)
    ax1.text(5.48, 1.35e-3, r"tol $10^{-3}$", ha="right", va="bottom", fontsize=6.1, color="#444444")
    ax1.annotate(
        f"{vals_l2r[2]:.3f}\n(15-PI drift)",
        xy=(2 + 1.5 * w, vals_l2r[2]), xytext=(2.85, 0.52),
        fontsize=6.1, color=C_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in suites_a])
    ax1.set_ylabel("Median Gap (log)", fontsize=7.6)
    ax1.set_title("(a) CC-LP Relative Gap (Lower Better)", pad=6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=True, edgecolor="#CCCCCC", columnspacing=0.9)

    suites_b = [
        ("BSDS500", "BSDS500 SLIC (3 images)"),
        ("DBLP 4k", "DBLP-Scholar ER 4k (3-seed)"),
        ("CIFAR 4k", "CIFAR10-CC 4k (3-seed)"),
        ("Amz-G 4k", "Amazon-Google ER 4k (3-seed)"),
        ("Amz Full", "Amazon-Google ER Full (n=4589)"),
        ("Cora 2.7k", "Cora-CC Full (n=2708)"),
        ("20NG 4k", "20NG-CC 4k (3-seed)"),
        ("20NG 8k", "20NG-CC 8k (3-seed, 20-rd polish)"),
    ]
    yb = np.arange(len(suites_b))
    h = 0.26
    r_lp = [f2j[k]["rounding"]["lp_round_cert_ratio_mean"] for _, k in suites_b]
    r_piv = [f2j[k]["rounding"]["pivot_ls_cert_ratio_mean"] for _, k in suites_b]
    r_fg = [f2j[k]["rounding"]["feature_greedy_ls_cert_ratio_mean"] for _, k in suites_b]

    ax2.barh(yb - h, r_lp, h, color=C_NAVY, label="LP-Round+LS (TropMET)")
    ax2.barh(yb, r_piv, h, color=C_AMBER, label="Pivot+LS")
    ax2.barh(yb + h, r_fg, h, color=C_SLATE, label="FeatureGreedy-LS")
    ax2.axvline(1.0, color="#222222", ls="--", lw=0.9)
    for i, (rl, rp) in enumerate(zip(r_lp, r_piv)):
        pct = f2j[suites_b[i][1]]["rounding"]["lp_vs_pivot_cost_reduction_pct"]
        col = C_NAVY if pct > 0.5 else ("#555555" if pct >= 0 else C_RED)
        ax2.text(
            max(rl, rp, r_fg[i]) + 0.015, yb[i],
            f"{rl:.3f} ({pct:+.1f}%)", va="center", ha="left", fontsize=6.1, color=col,
            fontweight="bold" if pct > 1.0 else "normal",
        )
    ax2.set_yticks(yb)
    ax2.set_yticklabels([s[0] for s in suites_b])
    ax2.invert_yaxis()
    ax2.set_xlim(0.95, 1.84)
    ax2.set_xlabel("Certified Ratio (Integer Cost / Dual LB)")
    ax2.set_title("(b) Rounding Ratios (vs. Pivot+LS % Gain)", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.30), ncol=2, frameon=True, edgecolor="#CCCCCC", columnspacing=0.8)

    _save_and_check(fig, "fig2_cclp_precond_and_rounding")


# =============================================================================
# Figure 3: Metric Repair Scaling (Organic & Hub) + Fair Multi-Core CPU PAF
# =============================================================================
def make_fig3() -> None:
    summary = _load_json(RES_DIR / "tier2_gate2_summary.json")
    f3j = summary["fig3_metric_repair_organic_vs_hub"]
    f1j = summary["fig1_scale_vram_oom"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.48), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.28, wspace=0.25)

    pbmc_arms = f3j["table_a_pure_organic"]["10x PBMC-5k JS-l2 4k (organic)"]["arms"]
    ng8_org = f3j["table_a_pure_organic"]["20NG-JS-l2 8k (organic)"]["arms"]
    ng8_hub = f3j["table_b_adversarial_hubs"]["20NG-JS-l2 8k (hubs=12)"]["arms"]
    ng16_g2 = f1j["n16384_organic_vs_real_cupdlpx"]
    ng16_b1 = f1j["n16384_organic_vs_paf_unprecond"]

    benches = [
        ("PBMC-5k\n4k (org)", pbmc_arms),
        ("20NG-JS\n8k (org)", ng8_org),
        ("20NG-JS\n8k (hub12)", ng8_hub),
        ("20NG-JS\n16k (org)", {
            "tropmet_dual_fista": {"wall_time_s_median": ng16_g2["tropmet_dual_fista"]["wall_time_s"]},
            "tropmet_pdhg": {"wall_time_s_median": ng16_g2["tropmet_pdhg"]["wall_time_s"]},
            "cupdlpx_ruiz_pc_p1": {"wall_time_s_median": ng16_g2["cupdlpx_ruiz_pc_p1"]["wall_time_s"]},
            "gpu_paf_pierra": {"wall_time_s_median": ng16_b1["gpu_paf_pierra"]["wall_time_s"]},
            "unprecond_pdhg": {"wall_time_s_median": ng16_b1["unprecond_pdhg"]["wall_time_s"]},
        }),
    ]
    arm_order = [
        ("tropmet_dual_fista", "TropMET Dual-FISTA", C_NAVY),
        ("tropmet_pdhg", "TropMET PDHG", C_BLUE),
        ("cupdlpx_ruiz_pc_p1", "cuPDLPx Ruiz+PC", C_CYAN),
        ("gpu_paf_pierra", "GPU-PAF (Pierra)", C_AMBER),
        ("unprecond_pdhg", "Unprecond. PDHG", C_SLATE),
    ]
    x = np.arange(len(benches))
    w = 0.16
    for j, (akey, albl, acol) in enumerate(arm_order):
        vals = [b[1][akey]["wall_time_s_median"] for b in benches]
        bars = ax1.bar(x + (j - 2) * w, vals, w, color=acol, label=albl)
        if akey in ("gpu_paf_pierra", "unprecond_pdhg"):
            bars[-1].set_hatch("///")
            bars[-1].set_alpha(0.78)

    sp_pbmc = pbmc_arms["gpu_paf_pierra"]["wall_time_s_median"] / pbmc_arms["tropmet_pdhg"]["wall_time_s_median"]
    sp_8o = ng8_org["cupdlpx_ruiz_pc_p1"]["wall_time_s_median"] / ng8_org["tropmet_dual_fista"]["wall_time_s_median"]
    sp_8h = ng8_hub["cupdlpx_ruiz_pc_p1"]["wall_time_s_median"] / ng8_hub["tropmet_pdhg"]["wall_time_s_median"]
    sp_16 = ng16_g2["cupdlpx_ruiz_pc_p1"]["wall_time_s"] / ng16_g2["tropmet_dual_fista"]["wall_time_s"]

    ax1.annotate(
        f"{sp_pbmc:.1f}x vs PAF",
        xy=(0 - 1 * w, pbmc_arms["tropmet_pdhg"]["wall_time_s_median"]),
        xytext=(0 - 0.5 * w, 46.0), ha="center", va="bottom",
        fontsize=6.0, color=C_BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75),
    )
    ax1.annotate(
        f"{sp_8o:.2f}x vs PC",
        xy=(1 - 2 * w, ng8_org["tropmet_dual_fista"]["wall_time_s_median"]),
        xytext=(1 - 0.5 * w, 31.0), ha="center", va="bottom",
        fontsize=6.0, color=C_NAVY, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75),
    )
    ax1.annotate(
        f"{sp_8h:.2f}x vs PC",
        xy=(2 - 1 * w, ng8_hub["tropmet_pdhg"]["wall_time_s_median"]),
        xytext=(2 - 0.2 * w, 36.0), ha="center", va="bottom",
        fontsize=6.0, color=C_BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75),
    )
    ax1.annotate(
        f"{sp_16:.2f}x vs PC",
        xy=(3 - 2 * w, ng16_g2["tropmet_dual_fista"]["wall_time_s"]),
        xytext=(3 - 0.8 * w, 128.0), ha="center", va="bottom",
        fontsize=6.0, color=C_NAVY, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75),
    )

    ax1.set_yscale("log")
    ax1.set_ylim(1.5, 255)
    ax1.set_xticks(x)
    ax1.set_xticklabels([b[0] for b in benches])
    ax1.set_ylabel("Median Wall-Clock (s)", fontsize=7.6)
    ax1.set_title(r"(a) $\ell_2$ Metric Repair Scaling (Organic & Hub)", pad=6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=True, edgecolor="#CCCCCC", columnspacing=0.6, handlelength=1.1)

    h2h = f3j["fair_cpu_paf_opt_head_to_head"]
    c1 = h2h["20ng_js_l2_4k_organic_32t"]
    c2 = h2h["20ng_js_l2_4k_organic_64t"]
    c3 = h2h["pbmc5k_js_l2_4k_organic_32t"]
    c4 = h2h["pbmc5k_bc_l2_4k_1scan_cert_32t"]
    c5 = h2h["20ng_js_l2_4k_hubs12_32t"]
    cpu_cases = [
        ("20NG\n32c", c1["tropmet_s"], c1["cpu_paf_opt_s"], f"{c1['speedup']:.1f}x", True),
        ("20NG\n64c", c2["tropmet_s"], c2["cpu_paf_opt_s"], f"{c2['speedup']:.1f}x", True),
        ("PBMC\n32c", c3["tropmet_s"], c3["cpu_paf_opt_s"], f">{c3['speedup_lower_bound']:.1f}x*", False),
        ("PBMC\nBC", c4["tropmet_s"], c4["cpu_paf_opt_s"], f"{c4['speedup']:.1f}x", True),
        ("20NG\nhub", c5["tropmet_s"], c5["cpu_paf_opt_s"], f"{c5['speedup']:.1f}x", True),
    ]
    xc = np.arange(len(cpu_cases))
    wc = 0.34
    t_gpu = [c[1] for c in cpu_cases]
    t_cpu = [c[2] for c in cpu_cases]
    ax2.bar(xc - wc / 2, t_gpu, wc, color=C_NAVY, label="TropMET (A100 GPU)")
    cbars = ax2.bar(xc + wc / 2, t_cpu, wc, color=C_RED, alpha=0.85, label="CPU-PAF (Numba FP32)")
    for idx, c in enumerate(cpu_cases):
        if not c[4]:
            cbars[idx].set_hatch("///")
        ax2.text(xc[idx], c[2] * 1.22, c[3], ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_NAVY)

    ax2.set_yscale("log")
    ax2.set_ylim(0.06, 380)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in cpu_cases], fontsize=6.7)
    ax2.set_ylabel("Wall-Clock Time (s)", fontsize=7.6)
    ax2.set_title("(b) TropMET vs. Fair Multi-Core CPU PAF", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True, edgecolor="#CCCCCC", columnspacing=0.8)

    _save_and_check(fig, "fig3_metric_repair_and_cpu")


# =============================================================================
# Figure 4: 3-Tier CSR vs atomicAdd Crossover + Local Tropical-Closure Lift
# =============================================================================
def make_fig4() -> None:
    rows4 = _load_csv(DATA_DIR / "fig4_atomic_vs_csr_crossover.csv")
    rows5 = _load_csv(DATA_DIR / "fig5_local_lift_and_boundaries.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.40), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.26, wspace=0.27)

    by_name = {r["benchmark"]: r for r in rows4}
    n_map = {
        "20NG-JS-l2 4k (hubs=12, 3-seed)": 4096,
        "20NG-JS-l2 8k (hubs=12, 3-seed)": 8192,
        "Cora-CC 2.7k (organic)": 2708,
        "20NG-CC 4k (organic, 3-seed)": 4096,
        "20NG-CC 8k (organic, 3-seed)": 8192,
    }
    short_map = {
        "20NG-JS-l2 4k (hubs=12, 3-seed)": "JS 4k",
        "20NG-JS-l2 8k (hubs=12, 3-seed)": "JS 8k",
        "Cora-CC 2.7k (organic)": "Cora",
        "20NG-CC 4k (organic, 3-seed)": "CC 4k",
        "20NG-CC 8k (organic, 3-seed)": "CC 8k",
    }
    order_keys = [
        "20NG-JS-l2 4k (hubs=12, 3-seed)",
        "20NG-JS-l2 8k (hubs=12, 3-seed)",
        "Cora-CC 2.7k (organic)",
        "20NG-CC 4k (organic, 3-seed)",
        "20NG-CC 8k (organic, 3-seed)",
    ]
    x4 = np.arange(len(order_keys))
    sp4 = [float(by_name[k]["csr_vs_atomic_per_iter_speedup"]) for k in order_keys]
    x4_labels = []
    for k in order_keys:
        n_v = n_map[k]
        E_v = n_v * (n_v - 1) // 2
        m_est = float(by_name[k]["csr_peak_active_ratio_mean"]) * E_v
        x4_labels.append(f"{short_map[k]}\n({_fmt_m(m_est)})")

    cols4 = [C_SLATE if s < 1.0 else C_NAVY for s in sp4]
    ax1.bar(x4, sp4, width=0.55, color=cols4, edgecolor="#222222", linewidth=0.5)
    ax1.axhline(1.0, color=C_RED, ls="--", lw=1.1)
    for i, s in enumerate(sp4):
        if s < 1.0:
            ax1.text(x4[i], s - 0.025, f"{s:.2f}x", ha="center", va="top", fontsize=6.6,
                     fontweight="bold", color="white")
        else:
            ax1.text(x4[i], s + 0.018, f"{s:.2f}x", ha="center", va="bottom", fontsize=6.7,
                     fontweight="bold", color=C_NAVY)
    ax1.text(1.0, 1.13, "L2-resident:\natomic faster", ha="center", fontsize=6.1, color="#555555", style="italic")
    ax1.text(3.55, 1.29, "L2 overflow: CSR +21%", fontsize=6.2, color=C_NAVY, fontweight="bold", ha="center")
    ax1.set_ylim(0.75, 1.38)
    ax1.set_xticks(x4)
    ax1.set_xticklabels(x4_labels, fontsize=6.7)
    ax1.set_xlabel(r"Benchmark (Peak Active Set Size $|\mathcal{A}|$)")
    ax1.set_ylabel("Per-Iter Speedup (Atomic / CSR)")
    ax1.set_title("(a) 3-Tier CSR vs. atomicAdd Crossover", pad=7)

    labels5 = ["20NG-BC-l1\n(s=42)", "20NG-BC-l1\n(hub12, 3-sd)", "CIFAR-SqCos\n(org, 3-sd)"]
    loc_gaps = [float(r["local_lift_rel_gap"]) for r in rows5]
    uni_gaps = [float(r["uniform_lift_rel_gap"]) for r in rows5]
    factors = [float(r["improvement_factor"]) for r in rows5]

    x5 = np.arange(len(rows5))
    w5 = 0.34
    ax2.bar(x5 - w5 / 2, uni_gaps, w5, color=C_AMBER, label=r"Uniform Lift ($d+\delta$)")
    ax2.bar(x5 + w5 / 2, loc_gaps, w5, color=C_NAVY, label="Local Tropical Lift")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-8, 12.0)
    for i, (ug, lg, fac) in enumerate(zip(uni_gaps, loc_gaps, factors)):
        f_txt = f"{fac/1e6:.2f}Mx" if fac >= 1e6 else (f"{fac/1e3:.1f}kx" if fac >= 1e3 else f"{fac:.1f}x")
        ax2.text(x5[i], max(ug, lg) * 1.65, f"{f_txt} tighter", ha="center", va="bottom",
                 fontsize=6.3, fontweight="bold", color=C_NAVY)
    ax2.set_xticks(x5)
    ax2.set_xticklabels(labels5, fontsize=6.7)
    ax2.set_ylabel(r"Certified Gap ($\delta_{\mathrm{lift}} \leq 2.2\times 10^{-16}$)", fontsize=7.2)
    ax2.set_title("(b) Local Tropical-Closure vs. Uniform Lift", pad=6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=True, edgecolor="#CCCCCC", columnspacing=0.8)

    _save_and_check(fig, "fig4_csr_and_local_lift")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 figures built and verified cleanly (300-DPI PNG + strict collision checks).")
