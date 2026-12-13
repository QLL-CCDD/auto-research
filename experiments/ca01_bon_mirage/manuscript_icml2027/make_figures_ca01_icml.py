#!/usr/bin/env python3
"""
Publication-grade Vector PDF Figure Generator for CA-01 (ICML 2027 Main Track).
Reads ONLY verified_ca01_stats.json.
Generates 3 crisp vector PDFs (+ 180 DPI PNG previews for visual overlap audit):
  - figures/fig1_cni_envelope.pdf
  - figures/fig2_closed_loop_passk.pdf
  - figures/fig3_tier_and_phase.pdf
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MS_DIR = pathlib.Path(__file__).resolve().parent
FIG_DIR = MS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_VAN = "#6E6A63"
C_NAIVE = "#B97A18"
C_CLONE = "#B83B24"
C_CRN = "#126E68"
C_DET = "#364B9A"
C_SOFT_RED = "#F4D6CE"


def beta_clone_delta(p_bar: float, kappa: float, n_cand: int) -> float:
    a = kappa * p_bar
    b = kappa * (1.0 - p_bar)
    e_fail_n = 1.0
    for j in range(n_cand):
        e_fail_n *= (b + j) / (a + b + j)
    return 100.0 * (1.0 - e_fail_n - p_bar)


def make_fig1(stats: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.38), constrained_layout=True)

    # Panel (a): Theorem 2 exact concavity f_N(q) = 1 - (1-q)^N - q
    q = np.linspace(0.0, 1.0, 400)
    styles = [
        (2, "#8C96A5", ":", "N=2"),
        (4, "#364B9A", "--", "N=4"),
        (8, C_CLONE, "-", "N=8 (ours)"),
        (16, "#5C1E14", "-.", "N=16"),
    ]
    for N, col, ls, lbl in styles:
        y = 100.0 * (1.0 - (1.0 - q) ** N - q)
        lw = 2.0 if N == 8 else 1.25
        ax1.plot(q, y, color=col, linestyle=ls, linewidth=lw, label=lbl)

    q_star = 1.0 - (8.0 ** (-1.0 / 7.0))
    y_star = 100.0 * (1.0 - (1.0 - q_star) ** 8 - q_star)
    ax1.scatter([q_star], [y_star], color=C_CLONE, s=34, zorder=6)
    ax1.annotate(
        f"$N\\!=\\!8$ peak: $+{y_star:.1f}$ pp\nat $q^*\\!=\\!{q_star:.3f}$",
        xy=(q_star, y_star),
        xytext=(0.38, 63.0),
        fontsize=7.2,
        color=C_CLONE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_CLONE, lw=0.9),
    )
    ax1.scatter([0.0, 1.0], [0.0, 0.0], color="#1C1B18", s=26, zorder=6)
    ax1.annotate(
        "Deterministic limit\n$q\\in\\{0,1\\}\\Rightarrow\\Delta_{\\mathrm{clone}}\\!\\equiv\\!0$",
        xy=(0.98, 1.8),
        xytext=(0.43, 10.0),
        fontsize=6.9,
        color="#333333",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
    )
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-2, 83)
    ax1.set_xlabel(r"Conditional success probability $q(s_{t^*}, a^{(1)})$")
    ax1.set_ylabel(r"Clone mirage $\Delta_{\mathrm{clone}}(N)$ (pp)")
    ax1.set_title(r"(a) Theorem 2 Concavity Envelope $f_N(q)$", fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, handlelength=1.7, borderpad=0.32)

    # Panel (b): Beta heterogeneity bifurcation (kappa) + empirical stars
    kappas = np.logspace(-2, 2.2, 200)
    p_pi05 = stats["slices"]["mw_pi05_f0"]["sr_pct"]["vanilla_n1"] / 100.0
    p_pi0 = stats["slices"]["mw_pi0_f0"]["sr_pct"]["vanilla_n1"] / 100.0
    y_pi05 = [beta_clone_delta(p_pi05, k, 8) for k in kappas]
    y_pi0 = [beta_clone_delta(p_pi0, k, 8) for k in kappas]

    ax2.semilogx(kappas, y_pi05, color=C_CLONE, lw=2.0, label=rf"$\pi_{{0.5}}$ ($\bar{{p}}={p_pi05:.2f}$, $N=8$)")
    ax2.semilogx(kappas, y_pi0, color=C_DET, lw=2.0, ls="--", label=rf"$\pi_0$ ($\bar{{p}}={p_pi0:.2f}$, $N=8$)")

    emp_pi05 = stats["slices"]["mw_pi05_f0"]["delta_pp"]["d_clone"]
    emp_pi0 = stats["slices"]["mw_pi0_f0"]["delta_pp"]["d_clone"]
    k_emp_05 = float(kappas[int(np.argmin(np.abs(np.asarray(y_pi05) - emp_pi05)))])
    k_emp_0 = float(kappas[int(np.argmin(np.abs(np.asarray(y_pi0) - emp_pi0)))])

    ax2.scatter([k_emp_05], [emp_pi05], marker="*", s=115, color=C_CLONE, edgecolor="white", linewidth=0.5, zorder=7)
    ax2.scatter([k_emp_0], [emp_pi0], marker="*", s=115, color=C_DET, edgecolor="white", linewidth=0.5, zorder=7)

    # Both empirical labels neatly placed on the open left half — ZERO overlap with lower-right legend!
    ax2.annotate(
        rf"Observed $\pi_{{0.5}}$: $+{emp_pi05:.1f}$ pp",
        xy=(k_emp_05, emp_pi05),
        xytext=(0.022, 42.5),
        fontsize=7.2,
        color=C_CLONE,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_CLONE, lw=0.9),
    )
    ax2.annotate(
        rf"Observed $\pi_0$: $+{emp_pi0:.1f}$ pp",
        xy=(k_emp_0, emp_pi0),
        xytext=(0.022, 24.5),
        fontsize=7.2,
        color=C_DET,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_DET, lw=0.9),
    )
    ax2.axvspan(0.01, 0.08, color="#EFECE6", alpha=0.6)
    ax2.text(0.013, 52.5, "Det.\nlimit", fontsize=6.8, color="#666666")
    ax2.set_xlim(0.01, 150)
    ax2.set_ylim(-2, 62)
    ax2.set_xlabel(r"Continuation-mixing concentration $\kappa$ (log scale)")
    ax2.set_ylabel(r"Expected clone gain $\Delta_{\mathrm{clone}}(8)$ (pp)")
    ax2.set_title(r"(b) Deterministic-to-Stochastic Bifurcation ($\kappa$)", fontweight="bold")
    ax2.grid(True, which="major", linestyle=":", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, borderpad=0.35)

    fig.savefig(FIG_DIR / "fig1_cni_envelope.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_cni_envelope.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig2(stats: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 2.42), constrained_layout=True)
    ks = [1, 2, 4, 8]
    k_keys = ["k=1", "k=2", "k=4", "k=8"]

    panel_specs = [
        (axes[0], "mw_pi05_f0", r"(a) $\pi_{0.5}$ (3.6B), $t^*=0$ ($n=32$)", r"$\rho_{\mathrm{mir}}=61.5\%$", (5.3, 64.0)),
        (axes[1], "mw_pi0_f0", r"(b) $\pi_0$ (3.3B), $t^*=0$ ($n=32$)", r"$\rho_{\mathrm{mir}}=83.3\%$", (5.3, 78.5)),
    ]
    for ax, key, title, rho_lbl, (bx, by) in panel_specs:
        m = stats["slices"][key]
        pk = m["pass_at_k_pct"]
        y_nai = [pk["naive_oracle"][k] for k in k_keys]
        y_cln = [pk["identical_clone"][k] for k in k_keys]
        y_crn = [pk["crn_locked"][k] for k in k_keys]
        y_det = [pk["det_cont"][k] for k in k_keys]

        ax.fill_between(ks, y_crn, y_nai, color=C_SOFT_RED, alpha=0.52, label="CNI Mirage")
        ax.plot(ks, y_nai, marker="o", ms=4.0, lw=1.8, color=C_NAIVE, label="Naive Oracle")
        ax.plot(ks, y_cln, marker="s", ms=3.8, lw=1.8, ls="--", color=C_CLONE, label="Identical-Clone")
        ax.plot(ks, y_det, marker="^", ms=3.6, lw=1.3, ls=":", color=C_DET, label="Det-Cont")
        ax.plot(ks, y_crn, marker="D", ms=3.8, lw=1.9, color=C_CRN, label="CRN-Locked")

        ax.text(
            bx,
            by,
            rho_lbl,
            fontsize=7.2,
            fontweight="bold",
            color=C_CLONE,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_CLONE, alpha=0.92, lw=0.7),
            zorder=8,
        )
        ax.set_xticks(ks)
        ax.set_xlim(0.7, 8.4)
        ax.set_ylim(34, 92)
        ax.set_xlabel(r"Candidate budget $k$")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.35)
    axes[0].set_ylabel("Unbiased Pass@$k$ SR (%)")
    axes[0].legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.94, ncol=1, borderpad=0.28)

    # Panel (c): Pooled t*=0 (n=64) vs Mid-Contact t*=20 (n=32) bar comparison (headroom for legend!)
    ax3 = axes[2]
    p0 = stats["slices"]["mw_pooled_f0"]["sr_pct"]
    p4 = stats["slices"]["mw_pooled_f4"]["sr_pct"]
    x = np.arange(2)
    w = 0.19
    vals = [
        ("Vanilla", [p0["vanilla_n1"], p4["vanilla_n1"]], C_VAN),
        ("CRN-Locked", [p0["crn_locked_n8"], p4["crn_locked_n8"]], C_CRN),
        ("Clone (0-div)", [p0["identical_clone_n8"], p4["identical_clone_n8"]], C_CLONE),
        ("Naive Oracle", [p0["naive_oracle_n8"], p4["naive_oracle_n8"]], C_NAIVE),
    ]
    for idx, (lbl, v, col) in enumerate(vals):
        pos = x + (idx - 1.5) * w
        bars = ax3.bar(pos, v, width=w * 0.90, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        for b, val in zip(bars, v):
            ax3.text(
                b.get_x() + b.get_width() / 2.0,
                val + 1.5,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#222222",
                fontweight="bold" if idx in (1, 2) else "normal",
            )
    ax3.set_xticks(x)
    ax3.set_xticklabels(
        [r"Initial $t^*=0$" + "\n" + r"($n=64$, $\rho=68.4\%$)", r"Mid-Contact $t^*=20$" + "\n" + r"($n=32$, $\rho=0.0\%$)"],
        fontsize=7.1,
    )
    ax3.set_ylim(0, 110)
    ax3.set_yticks([0, 20, 40, 60, 80, 100])
    ax3.set_ylabel("Pooled SR (%)")
    ax3.set_title("(c) Horizon Phase Transition", fontweight="bold")
    ax3.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax3.legend(loc="upper center", ncol=2, fontsize=6.2, frameon=True, framealpha=0.94, borderpad=0.25, columnspacing=0.6)

    fig.savefig(FIG_DIR / "fig2_closed_loop_passk.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_closed_loop_passk.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig3(stats: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.75, 2.52), constrained_layout=True)

    # Panel (a): Difficulty-tier concavity bars (Easy, Medium, Hard, Very Hard)
    tkeys = ["easy", "medium", "hard", "very_hard"]
    tlbls = [
        "Easy\n($\\rho\\!=\\!0\\%$)",
        "Medium\n($\\rho\\!=\\!85.7\\%$)",
        "Hard\n($\\rho\\!=\\!100\\%$)",
        "Very Hard\n($\\rho\\!=\\!37.5\\%$)",
    ]
    tiers = stats["tiers_mw_f0"]
    x = np.arange(len(tkeys))
    w = 0.20

    arms = [
        ("Vanilla", [tiers[k]["sr_pct"]["vanilla_n1"] for k in tkeys], C_VAN),
        ("CRN-Locked", [tiers[k]["sr_pct"]["crn_locked_n8"] for k in tkeys], C_CRN),
        ("Clone (0-div)", [tiers[k]["sr_pct"]["identical_clone_n8"] for k in tkeys], C_CLONE),
        ("Naive Oracle", [tiers[k]["sr_pct"]["naive_oracle_n8"] for k in tkeys], C_NAIVE),
    ]
    for idx, (lbl, v, col) in enumerate(arms):
        pos = x + (idx - 1.5) * w
        bars = ax1.bar(pos, v, width=w * 0.88, color=col, label=lbl, edgecolor="white", linewidth=0.4)
        for j, (b, val) in enumerate(zip(bars, v)):
            if val > 0.1:
                # For Easy (all 4 = 100%), write single clean "100%" over center bar instead of colliding 100100100100
                if j == 0:
                    if idx == 1:
                        ax1.text(x[0], 103.0, "all 100%", ha="center", va="bottom", fontsize=6.4, color="#333333", fontweight="bold")
                else:
                    ax1.text(
                        b.get_x() + b.get_width() / 2.0,
                        val + 1.5,
                        f"{val:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.2,
                        color="#222222",
                    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(tlbls, fontsize=7.1)
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Closed-Loop SR (%)")
    ax1.set_title(r"(a) Difficulty-Tier Concavity ($t^*=0$, $n=64$)", fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax1.legend(loc="upper right", ncol=2, fontsize=6.3, frameon=True, framealpha=0.94, borderpad=0.25, columnspacing=0.6)

    # Panel (b): Two-Regime Phase Diagram (Delta_CRN vs rho_mirage) — ZERO label collisions!
    ax2.axhspan(40, 114, color="#FCECE8", alpha=0.55)
    ax2.axhspan(-68, 30, color="#E4F3F0", alpha=0.55)
    ax2.axhline(40, color=C_CLONE, ls="--", lw=0.8, alpha=0.7)
    ax2.axhline(30, color=C_CRN, ls="--", lw=0.8, alpha=0.7)
    ax2.axhline(0, color="#888888", ls=":", lw=0.7)

    ax2.text(33.2, 109.0, "Continuation-Variance-Limited\n(Step-$t^*$ verifier bottlenecked)", ha="right", va="top", fontsize=6.6, color=C_CLONE, fontweight="bold")
    ax2.text(-1.2, -16.0, "Action-Selection-Limited\n(Verifiers capture true headroom)", ha="left", va="top", fontsize=6.6, color=C_CRN, fontweight="bold")

    s = stats["slices"]
    pts = [
        ("mw_pi05_f0", r"$\pi_{0.5}$ MT50 $t^*=0$", "o", C_CLONE, (18.5, 65.0)),
        ("mw_pi0_f0", r"$\pi_0$ MT50 $t^*=0$", "s", C_CLONE, (9.8, 96.0)),
        ("mw_pi05_f4", r"$\pi_{0.5}$ MT50 $t^*=20$", "o", C_CRN, (21.5, -53.0)),
        ("mw_pi0_f4", r"$\pi_0$ MT50 $t^*=20$", "s", C_NAIVE, (9.2, 47.0)),
    ]
    if "libero10_pi05_f0" in s:
        pts.append(("libero10_pi05_f0", r"$\pi_{0.5}$ LIBERO $t^*=0$", "^", C_DET, (s["libero10_pi05_f0"]["delta_pp"]["d_crn"] + 2.5, s["libero10_pi05_f0"]["rho_mirage_pct"] + 12.0)))
    if "libero10_pi05_f4" in s:
        pts.append(("libero10_pi05_f4", r"$\pi_{0.5}$ LIBERO $t^*=40$", "v", C_DET, (s["libero10_pi05_f4"]["delta_pp"]["d_crn"] + 2.5, s["libero10_pi05_f4"]["rho_mirage_pct"] - 14.0)))

    for k, lbl, mk, col, (tx, ty) in pts:
        m = s[k]
        px = m["delta_pp"]["d_crn"]
        py = m["rho_mirage_pct"]
        ax2.scatter([px], [py], marker=mk, s=54, color=col, edgecolor="white", linewidth=0.7, zorder=6)
        ax2.annotate(
            lbl,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.8,
            color="#1C1B18",
            fontweight="bold",
            va="center",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6),
        )

    # Tier reference diamonds cleanly positioned without touching any main label
    tier_pts = [
        ("hard", "Hard", (1.6, 100.0)),
        ("medium", "Med", (5.0, 72.0)),
        ("very_hard", "VHard", (29.2, 47.0)),
    ]
    for tkey, tshort, (tx, ty) in tier_pts:
        tm = tiers[tkey]
        px = tm["delta_pp"]["d_crn"]
        py = tm["rho_mirage_pct"]
        ax2.scatter([px], [py], marker="D", s=28, color="#4A4A4A", alpha=0.85, zorder=5)
        ax2.text(tx, ty, tshort, fontsize=6.4, color="#4A4A4A", va="center")

    # Phase-transition arrow for Pi0.5 from t*=0 to t*=20
    p05_0 = s["mw_pi05_f0"]
    p05_4 = s["mw_pi05_f4"]
    ax2.annotate(
        "",
        xy=(p05_4["delta_pp"]["d_crn"] - 0.3, p05_4["rho_mirage_pct"] + 7),
        xytext=(p05_0["delta_pp"]["d_crn"] - 0.3, p05_0["rho_mirage_pct"] - 7),
        arrowprops=dict(arrowstyle="->", color=C_DET, lw=1.25, ls="--", connectionstyle="arc3,rad=0.18"),
    )
    ax2.text(17.8, 12.0, "Mid-contact\nshift", fontsize=6.5, color=C_DET, fontweight="bold")

    ax2.set_xlim(-2.0, 34.2)
    ax2.set_ylim(-68, 114)
    ax2.set_xlabel(r"True CRN-locked headroom $\Delta_{\mathrm{CRN}}$ (pp)")
    ax2.set_ylabel(r"Mirage fraction $\rho_{\mathrm{mirage}}$ (%)")
    ax2.set_title("(b) Two-Regime Phase Diagram (Theorem 4)", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.35)

    fig.savefig(FIG_DIR / "fig3_tier_and_phase.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_tier_and_phase.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    stats = json.loads((MS_DIR / "verified_ca01_stats.json").read_text(encoding="utf-8"))
    make_fig1(stats)
    make_fig2(stats)
    make_fig3(stats)
    print("[FIGURES OK] Regenerated fig1, fig2, fig3 PDFs + 180-DPI PNGs")


if __name__ == "__main__":
    main()
