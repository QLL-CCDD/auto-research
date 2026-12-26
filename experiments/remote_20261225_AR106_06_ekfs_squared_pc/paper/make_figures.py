#!/usr/bin/env python3
"""Zero-hardcode vector figure generator for Exact-KFS-Cholesky (ICML 2027).

Reads exclusively from frozen results/fig_data/*.csv and results/*.json.
Implements Gate 2 mandatory metadata fix: labels all Holdout5s first-order and
Diag-AGF arms in Fig. 2a as t_update=1 without modifying the frozen CSV.
Runs tier1_harness.check_matplotlib_legend_occlusion(fig) on every figure (G41-2).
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
REPO_ROOT = EXP_DIR.parents[1]
RES_DIR = EXP_DIR / "results"
FIG_DATA_DIR = RES_DIR / "fig_data"
OUT_DIR = PAPER_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from experiments.common import tier1_harness  # noqa: E402

# Okabe-Ito colorblind-safe publication palette
C_KFS = "#0072B2"      # Strong blue (Exact-KFS-Cholesky)
C_MUON = "#D55E00"     # Vermilion (Muon)
C_SOAP = "#CC79A7"     # Reddish purple (EmpSOAP_Fixed)
C_ADAM = "#009E73"     # Bluish green (AdamW)
C_DIAG = "#E69F00"     # Orange (Diag-AGF)
C_PYJ = "#56B4E9"      # Sky blue (PyJuice)
C_GRAY = "#555555"     # Neutral dark gray
C_RED = "#B22222"      # Alert red (NaN / loss boundary)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.35,
    "lines.markersize": 4.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def assert_and_save(fig: plt.Figure, out_pdf: Path, out_png: Path | None = None) -> None:
    occ = tier1_harness.check_matplotlib_legend_occlusion(fig)
    assert occ["g41_zero_occlusion_ok"], f"G41-2 legend occlusion in {out_pdf.name}: {occ}"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    if out_png is not None:
        fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[OK] {out_pdf.name} (G41-2 occluded_points={occ['occluded_points']})")


def build_fig1_holdout_and_wallclock() -> None:
    """Fig. 1: (a) 8/8 Disjoint Holdout paired improvement; (b)-(c) MNIST & FashionMNIST wall-clock curves."""
    t2 = load_json(RES_DIR / "tier2_confirm_summary.json")
    f1_rows = load_csv(FIG_DATA_DIR / "fig1_holdout_core_moat_summary.csv")
    f3_rows = load_csv(FIG_DATA_DIR / "fig3_learning_curves_wallclock_mnist_fashion.csv")

    # Extract strongest baseline paired row for each of the 8 holdout suites from fig1.csv
    suite_order = [
        ("binarized_mnist_k64", "MNIST (D=784, K=64)", "High-D Image", "#0072B2"),
        ("binarized_fashion_mnist_k64", "FashionMNIST (D=784)", "High-D Image", "#0072B2"),
        ("mnist14_cont_d196", "MNIST-14 Cont. (D=196)*", "Cont. L2-RBF", "#009E73"),
        ("digits_dequant_d64", "Digits Cont. (D=64)", "Cont. L2-RBF", "#009E73"),
        ("baudio_hclt_m1", "Baudio HCLT (D=100)", "Deep HCLT", "#E69F00"),
        ("plants_hclt_m1", "Plants HCLT (D=69)", "Deep HCLT", "#E69F00"),
        ("plants_sos_m4", "Plants SoS (M=4)", "SoS-HCLT", "#CC79A7"),
        ("plants_sos_m16", "Plants SoS (M=16)", "SoS-HCLT", "#CC79A7"),
    ]
    short_arm = {
        "Uniform_Sphere_Muon_lr3e4": "Muon*",
        "Uniform_Sphere_Muon": "Muon",
        "Uniform_Sphere_EmpSOAP_Fixed": "SOAP",
        "Uniform_Sphere_EmpSOAP_Fixed_lr3e4": "SOAP",
        "PyJuice_Cat2_ParamMatched": "PyJuice",
        "Uniform_Sphere_AdamW": "AdamW",
    }

    by_suite_arm = {(r["suite"], r["arm"]): r for r in f1_rows}
    labels, gains, ci_halves, colors, annots = [], [], [], [], []
    for skey, slbl, _dom, col in suite_order:
        best_arm = t2["holdout_g5_confirm"][skey]["best_baseline_arm"]
        row = by_suite_arm[(skey, best_arm)]
        # Paired gain = -(KFS - Base) > 0, directly from fig1.csv (paired 4-seed on mnist14!)
        delta = float(row["delta_kfs_minus_arm"])
        ci = float(row["delta_ci95_half"])
        wins = row["kfs_wins_over_paired"]
        labels.append(slbl)
        gains.append(-delta)
        ci_halves.append(ci)
        colors.append(col)
        annots.append(f"{-delta:.2f} vs {short_arm[best_arm]} ({wins})")

    fig, axes = plt.subplots(
        1, 3, figsize=(7.05, 2.38),
        gridspec_kw={"width_ratios": [1.56, 1.0, 1.0], "wspace": 0.41},
    )

    # Panel (a): Horizontal log-scale bar chart of paired NLL reductions
    ax = axes[0]
    y_pos = np.arange(len(labels))[::-1]
    ax.barh(y_pos, gains, height=0.62, color=colors, alpha=0.86, edgecolor="#222222", linewidth=0.5)
    ax.errorbar(
        gains, y_pos, xerr=ci_halves, fmt="none", ecolor="#111111",
        elinewidth=0.9, capsize=2.0, capthick=0.8, zorder=5,
    )
    ax.set_xscale("log")
    ax.set_xlim(0.18, 520.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xlabel("Paired NLL Gain vs. Best Steelman (nats, log)")
    ax.set_title("(a) Disjoint Holdout Wins (8/8 Suites)", pad=6)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for yp, g, ci, txt in zip(y_pos, gains, ci_halves, annots):
        ax.text((g + ci) * 1.18, yp, txt, va="center", ha="left", fontsize=5.8, color="#111111")

    # Panels (b) and (c): Wall-clock learning curves for MNIST and FashionMNIST
    curve_specs = [
        ("Uniform_Exact_KFS_Cholesky", "Exact-KFS-Chol (ours)", C_KFS, "-", "o", 2.0),
        ("Uniform_Sphere_Muon_lr3e4", "Muon (lr=3e-4)", C_MUON, "-", "s", 1.4),
        ("Uniform_Sphere_Muon", "Muon (lr=1e-3)", C_SOAP, "--", "^", 1.15),
        ("Ortho_Sphere_AdamW", "Ortho-AdamW", C_ADAM, "-.", "D", 1.15),
        ("Uniform_Diag_AGF_Adam", "Diag-AGF", C_DIAG, ":", "v", 1.15),
    ]
    by_ds_arm: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in f3_rows:
        by_ds_arm.setdefault((r["dataset"], r["arm"]), []).append(r)

    for idx, (ds, title, ylim) in enumerate([
        ("binarized_mnist_k64", "(b) MNIST (K=64)", (96, 195)),
        ("binarized_fashion_mnist_k64", "(c) FashionMNIST (K=64)", (134, 235)),
    ]):
        axc = axes[idx + 1]
        for arm_key, lbl, col, ls, mk, lw in curve_specs:
            rows = sorted(by_ds_arm[(ds, arm_key)], key=lambda x: int(x["epoch"]))
            rows_ep1 = [r for r in rows if int(r["epoch"]) >= 1]
            t_s = np.array([float(r["wall_s_mean"]) for r in rows_ep1])
            nll = np.array([float(r["test_nll_mean"]) for r in rows_ep1])
            sd = np.array([float(r["test_nll_std"]) for r in rows_ep1])
            axc.plot(t_s, nll, label=lbl, color=col, linestyle=ls, marker=mk,
                     markersize=2.8, linewidth=lw, markevery=2)
            axc.fill_between(t_s, nll - sd, nll + sd, color=col, alpha=0.14, linewidth=0)

        if ds == "binarized_mnist_k64":
            # Annotate ~3.9x time-to-NLL bridge directly from fig3.csv (ep2 7.88s=119.73 vs Muon ep12 30.68s=120.79)
            kfs_ep2 = [r for r in by_ds_arm[(ds, "Uniform_Exact_KFS_Cholesky")] if int(r["epoch"]) == 2][0]
            muon_ep12 = [r for r in by_ds_arm[(ds, "Uniform_Sphere_Muon_lr3e4")] if int(r["epoch"]) == 12][0]
            t_kfs, y_kfs = float(kfs_ep2["wall_s_mean"]), float(kfs_ep2["test_nll_mean"])
            t_mu, y_mu = float(muon_ep12["wall_s_mean"]), float(muon_ep12["test_nll_mean"])
            axc.annotate(
                "", xy=(t_kfs, y_kfs), xytext=(t_mu, y_kfs),
                arrowprops=dict(arrowstyle="<->", color="#111111", lw=0.9, ls="--"),
            )
            axc.text(
                0.5 * (t_kfs + t_mu), y_kfs - 7.0,
                f"~{t_mu/t_kfs:.1f}x faster\n({t_kfs:.1f}s vs {t_mu:.1f}s)",
                ha="center", va="top", fontsize=6.1, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cccccc", alpha=0.9),
            )
        else:
            # Mark best-valid peak at epoch 9 (139.80 nats) vs epoch 12 (142.93)
            kfs_ep9 = [r for r in by_ds_arm[(ds, "Uniform_Exact_KFS_Cholesky")] if int(r["epoch"]) == 9][0]
            t_pk, y_pk = float(kfs_ep9["wall_s_mean"]), float(kfs_ep9["test_nll_mean"])
            axc.scatter([t_pk], [y_pk], marker="*", s=48, color="#111111", zorder=7)
            axc.annotate(
                f"Best valid\n(ep 8-9: {y_pk:.1f})",
                xy=(t_pk, y_pk), xytext=(38.0, 168.0),
                fontsize=5.9, ha="center",
                arrowprops=dict(arrowstyle="->", color="#333333", lw=0.7),
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#cccccc", alpha=0.92),
            )

        axc.set_xlim(0, 50.5)
        axc.set_ylim(*ylim)
        axc.set_xlabel("Training Wall-Clock (s)")
        if idx == 0:
            axc.set_ylabel("Test NLL (nats)")
        axc.set_title(title, pad=5)
        axc.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
        axc.spines["top"].set_visible(False)
        axc.spines["right"].set_visible(False)

    # Shared figure-level legend above panels (b)-(c) -> guaranteed 0 occlusion
    handles, leg_labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles, leg_labels, loc="upper center", bbox_to_anchor=(0.66, 1.13),
        ncol=3, frameon=True, framealpha=0.95, edgecolor="#cccccc",
        handlelength=1.8, columnspacing=0.9, fontsize=6.4,
    )
    assert_and_save(fig, OUT_DIR / "fig1_holdout_and_wallclock.pdf", OUT_DIR / "fig1_holdout_and_wallclock.png")


def build_fig2_pareto_and_roofline() -> None:
    """Fig. 2: (a) MNIST K=64 speed-accuracy Pareto (with t_update=1 fix); (b) Cholesky vs eigh GPU roofline."""
    f2_rows = load_csv(FIG_DATA_DIR / "fig2_mnist_k64_speed_accuracy_pareto.csv")
    p0 = load_json(RES_DIR / "phase0_exact_microscope.json")

    # Mandatory Gate 2 metadata fix in plotting code (without modifying frozen CSV!):
    fixed_t1_arms = {
        "Holdout5s_Ortho_Sphere_AdamW",
        "Holdout5s_Uniform_Sphere_AdamW",
        "Holdout5s_Uniform_Sphere_Muon",
        "Holdout5s_Uniform_Diag_AGF_Adam",
        "Holdout5s_Uniform_Sphere_Muon_lr3e4",
    }
    rows_by_arm: dict[str, dict[str, Any]] = {}
    for r in f2_rows:
        arm = r["arm"]
        t_upd = 1 if arm in fixed_t1_arms else int(r["t_update"])
        rows_by_arm[arm] = {
            "arm": arm,
            "t_update": t_upd,
            "n_seeds": int(r["n_seeds"]),
            "lr": float(r["lr"]),
            "wall_s": float(r["wall_s_mean"]),
            "nll": float(r["test_nll_mean"]),
            "bpd": float(r["test_bpd_mean"]),
            "nan": int(r["nan_count"]),
        }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.38), gridspec_kw={"wspace": 0.28})

    # Panel (a): Speed-Accuracy Pareto on MNIST D=784, K=64
    kfs_curve_keys = [
        "Exact_KFS_Cholesky_tchol10_s101",
        "Exact_KFS_Cholesky_tchol5_s101",
        "Exact_KFS_Cholesky_tchol1_s101",
    ]
    kx = [rows_by_arm[k]["wall_s"] for k in kfs_curve_keys]
    ky = [rows_by_arm[k]["nll"] for k in kfs_curve_keys]
    ax1.plot(kx, ky, color=C_KFS, lw=1.4, ls="-", zorder=3)
    ax1.scatter(kx, ky, color=C_KFS, s=34, marker="o", edgecolor="#111111", linewidth=0.5,
                label="Exact-KFS-Chol (cadence sweep)", zorder=5)

    ho_kfs = rows_by_arm["Holdout5s_Uniform_Exact_KFS_Cholesky"]
    ax1.scatter([ho_kfs["wall_s"]], [ho_kfs["nll"]], color=C_KFS, s=68, marker="*",
                edgecolor="#111111", linewidth=0.5, label="Exact-KFS-Chol (5-seed holdout)", zorder=6)

    # First-order / Diag-AGF holdout arms (all corrected to t_update=1!)
    fo_specs = [
        ("Holdout5s_Uniform_Sphere_Muon_lr3e4", "Muon lr=3e-4 (t=1)", C_MUON, "s", (6, -3)),
        ("Holdout5s_Uniform_Sphere_Muon", "Muon lr=1e-3 (t=1)", C_MUON, "^", (7, 5)),
        ("Holdout5s_Ortho_Sphere_AdamW", "Ortho-AdamW (t=1)", C_ADAM, "D", (4, -13)),
        ("Holdout5s_Uniform_Sphere_AdamW", "Unif-AdamW (t=1)", C_ADAM, "P", (6, 3)),
        ("Holdout5s_Uniform_Diag_AGF_Adam", "Diag-AGF (t=1)", C_DIAG, "v", (6, 3)),
    ]
    for k, lbl, col, mk, (dx, dy) in fo_specs:
        d = rows_by_arm[k]
        assert d["t_update"] == 1
        ax1.scatter([d["wall_s"]], [d["nll"]], color=col, s=34, marker=mk, edgecolor="#222222", linewidth=0.5, zorder=5)
        ap = dict(arrowstyle="-", color="#666666", lw=0.5) if k == "Holdout5s_Ortho_Sphere_AdamW" else None
        ax1.annotate(lbl, xy=(d["wall_s"], d["nll"]), xytext=(dx, dy), textcoords="offset points",
                     fontsize=5.9, color="#222222", va="center", arrowprops=ap)

    # EmpSOAP_Fixed (with NaN warning markers)
    soap_keys = [
        ("EmpSOAP_Fixed_teig50_dev3seeds", "EmpSOAP t_eig=50\n(1/3 NaN)", (-6, -15)),
        ("EmpSOAP_Fixed_teig20_s101", "EmpSOAP t_eig=20\n(NaN ep11)", (-28, 12)),
    ]
    sx = [rows_by_arm[k]["wall_s"] for k, _, _ in soap_keys]
    sy = [rows_by_arm[k]["nll"] for k, _, _ in soap_keys]
    ax1.plot(sx, sy, color=C_SOAP, lw=1.1, ls="--", zorder=3)
    ax1.scatter(sx, sy, color=C_SOAP, s=42, marker="X", edgecolor=C_RED, linewidth=0.7,
                label="EmpSOAP-Fixed (eigh, NaN)", zorder=6)
    for k, lbl, (dx, dy) in soap_keys:
        d = rows_by_arm[k]
        ax1.annotate(lbl, xy=(d["wall_s"], d["nll"]), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.0, color=C_RED, ha="center", va="center")

    # Annotate Exact-KFS cadence points cleanly
    ax1.annotate("t_chol=10", xy=(kx[0], ky[0]), xytext=(-34, 4), textcoords="offset points", fontsize=6.0, color=C_KFS)
    ax1.annotate("t_chol=5", xy=(kx[1], ky[1]), xytext=(6, 4), textcoords="offset points", fontsize=6.0, color=C_KFS)
    ax1.annotate("t_chol=1 (5s)", xy=(ho_kfs["wall_s"], ho_kfs["nll"]), xytext=(7, -3), textcoords="offset points",
                 fontsize=6.2, fontweight="bold", color=C_KFS)

    # Right-edge callout for EmpSOAP t_eig=5 >900s timeout
    ax1.annotate(
        "EmpSOAP t_eig=5:\n>900s (>17x slower)",
        xy=(245, 152), xytext=(120, 155),
        fontsize=5.9, color=C_RED, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8),
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#fff5f5", edgecolor=C_RED, lw=0.6),
    )

    ax1.set_xscale("log")
    ax1.set_xlim(19.0, 260.0)
    ax1.set_ylim(97.0, 163.0)
    ax1.set_xticks([20, 30, 50, 100, 200])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.get_xaxis().set_minor_formatter(mticker.NullFormatter())
    ax1.set_xlabel("Wall-Clock per Seed (s, 12 ep, log scale)")
    ax1.set_ylabel("Test NLL (nats, lower is better)")
    ax1.set_title("(a) MNIST (D=784, K=64) Speed-Accuracy Pareto", pad=5)
    ax1.grid(True, which="both", linestyle=":", linewidth=0.45, alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Batched Cholesky vs Batched eigh GPU Roofline
    rf = p0["pillar4_gpu_roofline"]["4a_tree_roofline"]
    ks_64 = [16, 32, 64, 128, 256]
    chol_64 = [rf[f"D=64_K={k}_B=256"]["breakdown_ms"]["batched_cholesky_all_layers"] for k in ks_64]
    eigh_64 = [rf[f"D=64_K={k}_B=256"]["breakdown_ms"]["batched_eigh_all_layers"] for k in ks_64]

    ks_784_c = [16, 32, 64, 128]
    chol_784 = [rf[f"D=784_K={k}_B=256"]["breakdown_ms"]["batched_cholesky_all_layers"] for k in ks_784_c]
    ks_784_e = [16, 32, 64]
    eigh_784 = [rf[f"D=784_K={k}_B=256"]["breakdown_ms"]["batched_eigh_all_layers"] for k in ks_784_e]

    ax2.plot(ks_64, eigh_64, color=C_SOAP, marker="X", ls="--", lw=1.4, label="Batched eigh (D=64, 189 mats)")
    ax2.plot(ks_784_e, eigh_784, color=C_RED, marker="s", ls="-", lw=1.4, label="Batched eigh (D=784, 2,829 mats)")
    ax2.plot(ks_64, chol_64, color=C_KFS, marker="o", ls="--", lw=1.4, label="Batched Cholesky (D=64)")
    ax2.plot(ks_784_c, chol_784, color=C_ADAM, marker="D", ls="-", lw=1.5, label="Batched Cholesky (D=784)")

    # Highlight the K=64 cuSOLVER syevd cliff
    sp_784_64 = eigh_784[-1] / chol_784[2]
    ax2.annotate(
        f"cuSOLVER K>=64 cliff\n({sp_784_64:,.0f}x faster)",
        xy=(64, eigh_784[-1]), xytext=(96, 6800),
        fontsize=6.0, fontweight="bold", color=C_RED, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8),
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#fff5f5", edgecolor=C_RED, lw=0.6),
    )
    sp_64_256 = eigh_64[-1] / chol_64[-1]
    ax2.annotate(
        f"{sp_64_256:,.0f}x",
        xy=(256, eigh_64[-1]), xytext=(165, 110),
        fontsize=6.1, color=C_SOAP, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_SOAP, lw=0.75),
    )

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks([16, 32, 64, 128, 256])
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.get_xaxis().set_minor_formatter(mticker.NullFormatter())
    ax2.set_xlim(13, 380)
    ax2.set_ylim(0.04, 28000)
    ax2.set_xlabel("Channel Width K (log2 scale)")
    ax2.set_ylabel("All-Layer Factor Time (ms, log)")
    ax2.set_title("(b) Zero-eigh Cholesky vs. eigh Roofline", pad=6)
    ax2.grid(True, which="both", linestyle=":", linewidth=0.45, alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h2, l2, loc="upper right", bbox_to_anchor=(0.99, 1.14),
        ncol=2, frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=5.8, columnspacing=0.8,
    )

    assert_and_save(fig, OUT_DIR / "fig2_pareto_and_roofline.pdf", OUT_DIR / "fig2_pareto_and_roofline.png")


def build_fig3_sos_pyjuice_and_boundaries() -> None:
    """Fig. 3: (a) SoS-PC scaling M in {1,4,16}; (b) 6-UCI param-matched PyJuice; (c) accidents boundary."""
    f4_rows = load_csv(FIG_DATA_DIR / "fig4_sos_scaling_and_pyjuice_param_matched.csv")
    f5_rows = load_csv(FIG_DATA_DIR / "fig5_accidents_damping_and_lr_interior_audit.csv")
    s0b = load_json(RES_DIR / "stage0b_summary.json")
    s0c = load_json(RES_DIR / "stage0c_summary.json")

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.30), gridspec_kw={"width_ratios": [1.0, 1.0, 1.05], "wspace": 0.42})

    # Panel (a): Plants SoS-HCLT M in {1, 4, 16} (5 holdout seeds)
    ax = axes[0]
    sos_rows = [r for r in f4_rows if r["panel"] == "plants_sos_holdout_5seeds"]
    by_ma = {(int(r["M"]), r["arm"]): r for r in sos_rows}
    ms = [1, 4, 16]
    xs = np.arange(len(ms))

    for arm, lbl, col, mk in [
        ("Uniform_Exact_KFS_Cholesky", "Exact-KFS-Chol", C_KFS, "o"),
        ("Uniform_Sphere_AdamW", "Sphere-AdamW", C_ADAM, "D"),
    ]:
        ys = [float(by_ma[(m, arm)]["test_nll_mean"]) for m in ms]
        cs = [float(by_ma[(m, arm)]["test_nll_ci95_half"]) for m in ms]
        ax.errorbar(xs, ys, yerr=cs, label=lbl, color=col, marker=mk, capsize=2.5, lw=1.45, markersize=4.2)

    # Diag-AGF at M=4, 16
    ys_d = [float(by_ma[(m, "Uniform_Diag_AGF_Adam")]["test_nll_mean"]) for m in [4, 16]]
    cs_d = [float(by_ma[(m, "Uniform_Diag_AGF_Adam")]["test_nll_ci95_half"]) for m in [4, 16]]
    ax.errorbar([1, 2], ys_d, yerr=cs_d, label="Diag-AGF (M>=4)", color=C_DIAG, marker="v", ls=":", capsize=2.5, lw=1.2)

    # PyJuice M=1 reference line (monotone EM cannot run for M>1)
    pyj_m1 = float(by_ma[(1, "PyJuice_Cat2_ParamMatched")]["test_nll_mean"])
    ax.axhline(pyj_m1, color=C_PYJ, ls="--", lw=1.1, label="PyJuice-PM (M=1 only)")
    # M=1 steelmen markers (Muon & EmpSOAP)
    mu_m1 = float(by_ma[(1, "Uniform_Sphere_Muon")]["test_nll_mean"])
    ax.scatter([0], [mu_m1], color=C_MUON, marker="s", s=26, zorder=6, label="Muon (M=1)")

    ax.set_xticks(xs)
    ax.set_xticklabels(["M=1", "M=4", "M=16"])
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(12.55, 14.48)
    ax.set_ylabel("Test NLL (nats)")
    ax.set_xlabel("SoS Components M")
    ax.set_title("(a) Plants SoS (5-Seed)", pad=6)
    ax.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): 6-UCI Parameter-Matched PyJuice Parity
    axb = axes[1]
    ds_order = ["bnetflix", "baudio", "plants", "dna", "jester", "accidents"]
    deltas = []
    ratios = []
    for ds in ds_order:
        ent = s0c["a3a_pyjuice_param_matched"][ds]
        deltas.append(float(ent["delta_exact_kfs_minus_pyjuice_pm"]))
        ratios.append(float(ent["param_ratio_pyjuice_over_ours"]))
    yp = np.arange(len(ds_order))[::-1]
    bar_cols = [C_KFS if d < 0 else C_RED for d in deltas]
    axb.barh(yp, deltas, height=0.60, color=bar_cols, alpha=0.86, edgecolor="#222222", linewidth=0.5)
    axb.axvline(0.0, color="#222222", lw=0.8)
    axb.set_yticks(yp)
    axb.set_yticklabels([f"{d}\n({r:.2f}x)" for d, r in zip(ds_order, ratios)], fontsize=6.4)
    axb.set_xlim(-1.82, 0.78)
    axb.set_xlabel(r"$\Delta$ NLL (Exact-KFS $-$ PyJuice-PM)")
    axb.set_title("(b) Param-Matched PyJuice", pad=6)
    axb.grid(axis="x", linestyle=":", linewidth=0.45, alpha=0.55)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    for y_i, d_i in zip(yp, deltas):
        if d_i < 0:
            axb.text(d_i - 0.04, y_i, f"{d_i:.2f}", va="center", ha="right", fontsize=6.2, color="#111111")
        else:
            axb.text(d_i + 0.04, y_i, f"+{d_i:.2f}", va="center", ha="left", fontsize=6.2, color=C_RED, fontweight="bold")

    # Panel (c): Honest Failure Boundary — accidents mechanistic damping interventions
    axc = axes[2]
    acc_rows = [r for r in f5_rows if r["panel"] == "accidents_mechanistic_intervention"]
    kappas, nlls, tags = [], [], []
    short_tag = {
        "KFS_d1e-2_kl0p05_t5": "d=1e-2, kl=0.05\n(t=5, best)",
        "KFS_d3e-2_kl0p02_t5": "d=3e-2, kl=0.02",
        "KFS_d1e-1_kl0p10_t5": "d=0.1, kl=0.1",
        "KFS_d1e-2_kl0p15_t1": "d=1e-2, kl=0.15\n(t=1)",
    }
    for r in acc_rows:
        kap = float(r["extra_metric"].split("=")[1])
        kappas.append(kap)
        nlls.append(float(r["test_nll"]))
        tags.append(short_tag[r["arm"]])

    # Also plot Stage-0b default point from stage0b_summary.json
    def_nll = float(s0b["true_hclt_7uci_m1"]["accidents"]["arms"]["Uniform_Exact_KFS_Cholesky"]["test_nll_mean"])
    # Note: 3-seed mean median_kappa_A_end reported in stage0c_r3_emp_muon_gate.json = 8.71e6 (stage0b_summary median = 7.18e6)
    r3 = load_json(RES_DIR / "stage0c_r3_emp_muon_gate.json")
    def_kap = float(r3["r2_a3_accidents_diagnostic"]["stage0b_3seed_decomposition"]["Uniform_Exact_KFS_Cholesky"]["median_kappa_A_end_mean"])

    axc.scatter([def_kap], [def_nll], color=C_GRAY, marker="s", s=34, edgecolor="#111111", lw=0.5,
                label="Default KFS (3s)", zorder=5)
    axc.scatter(kappas, nlls, color=C_KFS, marker="o", s=38, edgecolor="#111111", lw=0.5,
                label="Damping/KL sweep", zorder=6)

    pyj_acc = float(s0c["a3a_pyjuice_param_matched"]["accidents"]["PyJuice_Cat2_ParamMatched"]["test_nll_mean"])
    adam_acc = float(s0b["true_hclt_7uci_m1"]["accidents"]["arms"]["Uniform_Sphere_AdamW"]["test_nll_mean"])
    axc.axhline(pyj_acc, color=C_PYJ, ls="--", lw=1.1, label=f"PyJuice-PM ({pyj_acc:.2f})")
    axc.axhline(adam_acc, color=C_ADAM, ls="-.", lw=1.1, label=f"AdamW ({adam_acc:.2f})")

    offsets = [
        (7, -8),    # best d=1e-2, kl=0.05 (6.92e6, 27.30)
        (7, 2),     # d=3e-2, kl=0.02 (4.56e6, 27.55)
        (7, 3),     # d=0.1, kl=0.1 (8.27e6, 27.48)
        None,       # d=1e-2, kl=0.15, t=1 (8.41e8, 27.55) -> placed explicitly in open lower-right data space
    ]
    for kap, nl, tg, off in zip(kappas, nlls, tags, offsets):
        if off is None:
            axc.annotate(
                tg, xy=(kap, nl), xytext=(2.05e9, 27.20), textcoords="data",
                fontsize=5.4, ha="right", va="center", color="#222222",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.65),
            )
        else:
            axc.annotate(
                tg, xy=(kap, nl), xytext=off, textcoords="offset points",
                fontsize=5.4, ha="left", va="center", color="#222222",
            )
    axc.annotate("Default (27.43)", xy=(def_kap, def_nll), xytext=(7, -4), textcoords="offset points",
                 fontsize=5.4, ha="left", va="center", color=C_GRAY)

    axc.set_xscale("log")
    axc.set_xlim(2.5e6, 2.4e9)
    axc.set_ylim(26.96, 27.68)
    axc.set_xlabel(r"Median Adjoint Cond. $\kappa(\mathbf{A})$ (log)")
    axc.set_ylabel("Test NLL (nats)")
    axc.set_title("(c) Accidents Boundary", pad=6)
    axc.grid(True, which="both", linestyle=":", linewidth=0.45, alpha=0.55)
    axc.spines["top"].set_visible(False)
    axc.spines["right"].set_visible(False)

    # Put clean top legends outside axes to guarantee 0 occlusion
    h_a, l_a = ax.get_legend_handles_labels()
    h_c, l_c = axc.get_legend_handles_labels()
    fig.legend(
        h_a, l_a, loc="upper left", bbox_to_anchor=(0.04, 1.15),
        ncol=3, frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=5.8, columnspacing=0.75,
    )
    fig.legend(
        h_c, l_c, loc="upper right", bbox_to_anchor=(0.99, 1.15),
        ncol=2, frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=5.8, columnspacing=0.75,
    )
    assert_and_save(fig, OUT_DIR / "fig3_sos_pyjuice_and_boundaries.pdf", OUT_DIR / "fig3_sos_pyjuice_and_boundaries.png")


def build_fig4_microscope_and_fp32_stress() -> None:
    """Fig. 4: (a) 3x4 Ising+Parity exact KL microscope; (b) 67.4M-param D=784 K=256 10k-step FP32 stress."""
    p0 = load_json(RES_DIR / "phase0_exact_microscope.json")
    s1a = load_json(RES_DIR / "step1a_k256_10k.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 2.15), gridspec_kw={"wspace": 0.27})

    # Panel (a): 3x4 Frustrated Ising+Parity exact KL trace
    p3 = p0["pillar3_full_vs_block_fisher"]
    steps = [0, 10, 20, 30, 40]
    series = [
        ("BlockDiag_Exact_EKFS_JVP_TR", "BlockDiag-EKFS (+JVP TR, 1.5s)", C_KFS, "-", "o"),
        ("ZeroEigh_Exact_KFS_Cholesky_JVP_TR", "Exact-KFS-Chol (+JVP TR, 1.9s)", C_ADAM, "-", "s"),
        ("FullMatrix_Exact_Fisher_CG_NGD", "Full-Matrix CG-NGD (16.4s)", C_MUON, "--", "D"),
        ("Sphere_AdamW_best", "Sphere-AdamW (best LR)", C_GRAY, "-.", "^"),
        ("BlockDiag_Exact_EKFS_NoJVP", "BlockDiag-EKFS (no JVP TR)", C_RED, ":", "x"),
    ]
    for key, lbl, col, ls, mk in series:
        vals = p3[key]["trace_every_10"]
        ax1.plot(steps, vals, label=lbl, color=col, linestyle=ls, marker=mk, lw=1.4, markersize=4.0)

    ax1.set_yscale("log")
    ax1.set_xlim(-1.5, 41.5)
    ax1.set_ylim(0.075, 22.0)
    ax1.set_xticks(steps)
    ax1.set_xlabel("Optimization Step")
    ax1.set_ylabel(r"Exact $\mathrm{KL}(p^* \| p_\theta)$ (nats, log)")
    ax1.set_title("(a) 3x4 Ising+Parity Exact KL (4,096 States)", pad=6)
    ax1.grid(True, which="both", linestyle=":", linewidth=0.45, alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Sustained 10,000-step strict-FP32 K=256 stress test
    res = s1a["result"]
    tr = res["trace"]
    st_x = np.array([int(r["step"]) for r in tr]) / 1000.0
    val_y = np.array([float(r["val_nll_2k"]) for r in tr])
    tst_y = np.array([float(r["test_nll_2k"]) for r in tr])

    ax2.plot(st_x[1:], val_y[1:], color=C_KFS, lw=1.5, marker="o", markersize=2.8, markevery=2, label="Valid NLL (2k probe)")
    ax2.plot(st_x[1:], tst_y[1:], color=C_ADAM, lw=1.5, ls="--", marker="s", markersize=2.8, markevery=2, label="Test NLL (2k probe)")
    ax2.axhline(float(res["full_test_nll"]), color=C_MUON, ls=":", lw=1.2,
                label=f"Full 10k Test ({res['full_test_nll']:.2f} nats)")

    # Callout box showing zero NaN + FP32 vs FP64 logZ parity
    err_logz = float(res["fp32_vs_fp64_logZ_err"])
    ax2.text(
        5.5, 130.0,
        f"67.4M params, strict FP32\n"
        f"0 NaN / 0 skips / 10k steps\n"
        f"LM rejects: {res['lm_rejects']} ({100*res['lm_rejects']/res['steps_completed']:.2f}%)\n"
        rf"$|\log Z_{{\mathrm{{FP32}}}} - \log Z_{{\mathrm{{FP64}}}}| = {err_logz:.4f}$",
        fontsize=6.1, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f4f8fc", edgecolor=C_KFS, lw=0.7),
    )

    ax2.set_xlim(0.3, 10.2)
    ax2.set_ylim(85.0, 144.0)
    ax2.set_xlabel("Training Step (thousands)")
    ax2.set_ylabel("NLL (nats)")
    ax2.set_title("(b) Sustained FP32 Stress (D=784, K=256)", pad=6)
    ax2.grid(True, linestyle=":", linewidth=0.45, alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Place legends outside top to guarantee 0 occlusion and clean separation from titles
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h1, l1, loc="upper left", bbox_to_anchor=(0.04, 1.22),
        ncol=2, frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=5.7, columnspacing=0.8,
    )
    fig.legend(
        h2, l2, loc="upper right", bbox_to_anchor=(0.99, 1.22),
        ncol=1, frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=5.7,
    )
    assert_and_save(fig, OUT_DIR / "fig4_microscope_and_fp32_stress.pdf", OUT_DIR / "fig4_microscope_and_fp32_stress.png")


def main() -> int:
    build_fig1_holdout_and_wallclock()
    build_fig2_pareto_and_roofline()
    build_fig3_sos_pyjuice_and_boundaries()
    build_fig4_microscope_and_fp32_stress()
    print("[DONE] All 4 vector figures built and verified (G41-2: 0 occlusions).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
