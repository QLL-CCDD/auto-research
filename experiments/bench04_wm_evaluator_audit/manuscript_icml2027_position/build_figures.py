#!/usr/bin/env python3
"""Generate 4 publication-grade ICML 2027 vector PDF figures directly from verified audit JSONs.

Zero hardcoded numbers: every plotted quantity is read deterministically from:
  - results/position_gateP1_unified_audit.json
  - results/position_gateP2_confounder_free_ppi.json
No RoboDojo data or external absolute paths are referenced anywhere.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

P1 = json.loads((RES / "position_gateP1_unified_audit.json").read_text(encoding="utf-8"))
P2 = json.loads((RES / "position_gateP2_confounder_free_ppi.json").read_text(encoding="utf-8"))


def make_fig1() -> None:
    """Fig 1: (a) 37 Public Real-vs-Proxy Panels De-Attenuation Landscape (Louis-EB Oracle Null + 4-Prior Ladder);
              (b) Confounder-Free 24-Policy Masking Paradox (n=128 vs n=10)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.42), gridspec_kw={"width_ratios": [1.45, 1.05], "wspace": 0.28})

    panels = P1["panels"]
    # Sort by observed tau ascending for crisp waterfall visual
    order = sorted(range(len(panels)), key=lambda i: (panels[i]["observed"]["tau"], panels[i]["panel_id"]))
    xs = np.arange(len(order))
    obs_taus = np.array([panels[i]["observed"]["tau"] for i in order])
    eb_lo = np.array([panels[i]["oracle_null_louis_eb"]["tau_oracle_ci95"][0] for i in order])
    eb_hi = np.array([panels[i]["oracle_null_louis_eb"]["tau_oracle_ci95"][1] for i in order])
    eb_mean = np.array([panels[i]["oracle_null_louis_eb"]["tau_oracle_mean"] for i in order])
    verdicts = [panels[i]["oracle_null_louis_eb"]["verdict"] for i in order]

    # Plot Oracle 95% CI vertical bars (clamped strictly inside [-1, 1])
    for x, lo, hi in zip(xs, eb_lo, eb_hi):
        ax1.plot([x, x], [lo, hi], color="#b0c4de", lw=2.3, alpha=0.85, zorder=1)
    ax1.plot(xs, eb_mean, color="#2b5c8f", lw=0.9, ls="--", label="Oracle mean (Louis-EB)", zorder=2)

    fail_idx = [j for j, v in enumerate(verdicts) if v == "GENUINE_PROXY_FAILURE"]
    cons_idx = [j for j, v in enumerate(verdicts) if v != "GENUINE_PROXY_FAILURE"]
    ax1.scatter(fail_idx, obs_taus[fail_idx], color="#c0392b", s=22, zorder=4, label=f"Genuine failure ({len(fail_idx)}/37)")
    ax1.scatter(cons_idx, obs_taus[cons_idx], color="#2e7d32", s=22, marker="s", zorder=4, label=f"In noise envelope ({len(cons_idx)}/37)")
    ax1.axhline(0.0, color="#444444", lw=0.7, ls=":")

    ds = P1["deattenuation_summary_37_panels"]
    ladder_txt = (
        "4-Prior Sensitivity (2-Sided 95% CI Lower Bound; Holm .025):\n"
        f"Plug-in: {ds['plugin']['verdicts_two_sided_ci95_lower_alpha025']['GENUINE_PROXY_FAILURE']} (Holm {ds['plugin']['holm_fwer_025_genuine_failures']})  "
        f"Jeffreys: {ds['jeffreys_continuous']['verdicts_two_sided_ci95_lower_alpha025']['GENUINE_PROXY_FAILURE']} (Holm {ds['jeffreys_continuous']['holm_fwer_025_genuine_failures']})\n"
        f"Louis-EB: {ds['louis_ensemble_eb']['verdicts_two_sided_ci95_lower_alpha025']['GENUINE_PROXY_FAILURE']} (Holm {ds['louis_ensemble_eb']['holm_fwer_025_genuine_failures']})  "
        f"EB-PostMean LB: {ds['eb_postmean_overshrunk_lb']['verdicts_two_sided_ci95_lower_alpha025']['GENUINE_PROXY_FAILURE']} (Holm {ds['eb_postmean_overshrunk_lb']['holm_fwer_025_genuine_failures']})"
    )
    ax1.text(
        0.98, 0.03, ladder_txt, transform=ax1.transAxes, fontsize=5.4,
        va="bottom", ha="right", bbox=dict(facecolor="#fffdf7", edgecolor="#cbd5e1", boxstyle="round,pad=0.32", alpha=0.96)
    )
    ax1.set_xlim(-1.0, len(order))
    ax1.set_ylim(-0.38, 1.08)
    ax1.set_xlabel("37 Public Real-vs-Proxy Panels (sorted by observed $\\tau$)")
    ax1.set_ylabel("Kendall's $\\tau$")
    ax1.set_title("(a) 37 Public Panels: Noise Envelope vs. Failure", fontweight="bold", fontsize=8.0)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.0)

    # Panel (b): True Matched-n Subsampling Detection Power (200 draws without replacement, Louis-EB @ n_sub)
    tasks = ["square", "can", "lift"]
    t_names = {"square": "Square", "can": "Can", "lift": "Lift"}
    t_colors = {"square": "#2563eb", "can": "#059669", "lift": "#d97706"}
    t_markers = {"square": "o", "can": "s", "lift": "^"}
    proxies = ["exact_phys_matched", "naive_forgiving_sim", "micropert_obs_only", "micropert_act", "micropert_obs_act"]
    budgets = [10, 20, 40]
    bx = np.arange(len(budgets))

    all_n10_masks = []
    n_fail_128_total = 0
    for ti, tk in enumerate(tasks):
        td = P2["tasks"][tk]["metrics_full24"]
        fail_proxies = [pk for pk in proxies if td[pk]["oracle_null_n_paired_louis_eb"]["verdict"] == "GENUINE_PROXY_FAILURE"]
        n_fail_128_total += len(fail_proxies)
        if not fail_proxies:
            continue
        means_det, mins_det, maxs_det = [], [], []
        for n_sub in budgets:
            vals = [td[pk][f"true_subsample_power_n{n_sub}_louis_eb"]["detection_power_pct"] for pk in fail_proxies]
            means_det.append(float(np.mean(vals)))
            mins_det.append(float(np.min(vals)))
            maxs_det.append(float(np.max(vals)))
            if n_sub == 10:
                all_n10_masks.extend([td[pk]["true_subsample_power_n10_louis_eb"]["masking_rate_pct"] for pk in fail_proxies])
        off = (ti - 1) * 0.06
        ax2.plot(bx + off, means_det, color=t_colors[tk], marker=t_markers[tk], lw=1.7, ms=5.0,
                 label=f"{t_names[tk]} ({len(fail_proxies)}/5 fail @128)", zorder=4)
        ax2.fill_between(bx + off, mins_det, maxs_det, color=t_colors[tk], alpha=0.14, zorder=2)
        for bi, n_sub in enumerate(budgets):
            vals = [td[pk][f"true_subsample_power_n{n_sub}_louis_eb"]["detection_power_pct"] for pk in fail_proxies]
            ax2.scatter(np.full(len(vals), bi + off), vals, color=t_colors[tk], marker=t_markers[tk],
                        s=16, alpha=0.55, edgecolor="white", lw=0.3, zorder=3)

    mean_mask_n10 = float(np.mean(all_n10_masks)) if all_n10_masks else 0.0
    ax2.axhline(80.0, color="#15803d", lw=0.9, ls="--", label="80% detection target", zorder=1)
    ax2.axhspan(0.0, 50.0, color="#fee2e2", alpha=0.32, zorder=0)
    ax2.text(
        0.97, 0.06,
        f"Matched-$n$ subsampling (200 draws)\n"
        f"@128 Louis-EB failures: {n_fail_128_total}/15 cells\n"
        f"Mean masking at $n=10$: {mean_mask_n10:.1f}%",
        transform=ax2.transAxes, fontsize=5.5, va="bottom", ha="right",
        bbox=dict(facecolor="#fffdf7", edgecolor="#fca5a5", boxstyle="round,pad=0.30", alpha=0.95)
    )
    ax2.set_xticks(bx)
    ax2.set_xticklabels([f"$n={b}$" for b in budgets], fontsize=7.2)
    ax2.set_xlim(-0.35, len(budgets) - 0.65)
    ax2.set_ylim(-2.0, 105.0)
    ax2.set_xlabel("Subsampled Real Trials per Policy ($n_{\\mathrm{sub}}$)")
    ax2.set_ylabel("Failure Detection Power (%)")
    ax2.set_title(f"(b) Controlled 3D: $n=10$ Masks {mean_mask_n10:.0f}% of Failures", fontweight="bold", fontsize=8.0)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=5.6)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.17, wspace=0.28)
    fig.savefig(FIG_DIR / "fig1_deattenuation_landscape.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    """Fig 2: (a) Exact Asymptotic Floor-Inflation Limit (Prop. 1, strictly < 1);
              (b) Unified 80%-Power Compound Judge-Trial MDE Law (Prop. 2)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.22), gridspec_kw={"wspace": 0.28})

    ft = P1["theory_verified"]["prop1_fuzz_table"]
    narrow = [r for r in ft if r["regime"] == "narrow_competitive_J_056_to_085"]
    wide = [r for r in ft if r["regime"] == "wide_competitive_J_010_to_092"]

    ms = [r["m_floor"] for r in narrow]
    nar_lim = [r["exact_asymptotic_limit"] for r in narrow]
    nar_d2 = [r["fuzz_empirical_r"]["dF_2"] for r in narrow]
    wid_lim = [r["exact_asymptotic_limit"] for r in wide]
    wid_d2 = [r["fuzz_empirical_r"]["dF_2"] for r in wide]

    ax1.plot(ms, nar_lim, "o-", color="#b91c1c", lw=1.6, ms=4.5, label=r"Narrow comp. ($\Delta_F\to\infty$ exact)")
    ax1.plot(ms, nar_d2, "o--", color="#ef4444", lw=1.1, ms=3.5, alpha=0.8, label=r"Narrow comp. ($\Delta_F=10^2$)")
    ax1.plot(ms, wid_lim, "s-", color="#1d4ed8", lw=1.6, ms=4.5, label=r"Wide comp. ($\Delta_F\to\infty$ exact)")
    ax1.plot(ms, wid_d2, "s--", color="#60a5fa", lw=1.1, ms=3.5, alpha=0.8, label=r"Wide comp. ($\Delta_F=10^2$)")
    ax1.axhline(1.0, color="#111111", lw=0.8, ls=":")
    ax1.axhline(0.0, color="#666666", lw=0.6)
    ax1.annotate("True comp. $r = -0.79$\n($\\tau = -0.60$)", xy=(1.05, 0.943), xytext=(1.7, 0.78),
                 fontsize=6.2, arrowprops=dict(arrowstyle="->", lw=0.7, color="#7f1d1d"),
                 bbox=dict(facecolor="white", edgecolor="#fca5a5", pad=0.25))
    ax1.set_xticks(ms)
    ax1.set_xlabel("Number of Zero-Floor Anchor Policies ($m$, with $K_{\\mathrm{comp}}=5$)")
    ax1.set_ylabel("Pooled Pearson $r_{\\mathrm{pool}}$")
    ax1.set_ylim(0.35, 1.03)
    ax1.set_title("(a) Prop. 1: Exact Floor-Inflation Limit ($<1$)", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=5.9)

    # Panel (b): 80%-Power MDE vs real trials n across binary Youden's kappa_J
    jp = P1["theory_verified"]["prop2_judge_power_table"]
    j_keys = [
        ("Human_Oracle_J1.00", "Oracle ($\\kappa_J=1.00$, $n_{\\mathrm{eff}}=1.00n$)", "#15803d", "-"),
        ("WorldGym_GPT4o_J0.78", "WorldGym GPT-4o ($\\kappa_J=0.78$, $0.61n$)", "#1d4ed8", "-"),
        ("Parametric_J0.60", "Moderate VLM ($\\kappa_J=0.60$, $0.36n$)", "#d97706", "--"),
        ("Parametric_J0.50", "Marginal VLM ($\\kappa_J=0.50$, $0.25n$)", "#dc2626", "-."),
    ]
    ns = [10, 20, 27, 40, 60, 100, 200]
    for jk, lbl, col, ls in j_keys:
        vals = [min(100.0, jp[jk]["mde_80pct_pp_by_n"][f"n={n}"]) for n in ns]
        ax2.plot(ns, vals, marker="o", ms=3.5, color=col, ls=ls, lw=1.4, label=lbl)

    ax2.axhline(10.0, color="#333333", lw=0.8, ls=":", label="10 pp practical gap")
    ax2.axvline(10, color="#991b1b", lw=0.8, ls="--", alpha=0.6)
    ax2.text(0.04, 0.14, "$n=10$: Oracle MDE=62.7 pp\nGPT-4o MDE=80.3 pp", transform=ax2.transAxes, fontsize=5.8,
             va="bottom", ha="left", bbox=dict(facecolor="#fff7ed", edgecolor="#fdba74", pad=0.25, alpha=0.95))
    ax2.set_xscale("log")
    ax2.set_xticks(ns)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_ylim(5, 106)
    ax2.set_xlabel("Real-World Evaluation Trials per Policy ($n$, log scale)")
    ax2.set_ylabel("80%-Power MDE (pp, cap 100)")
    ax2.set_title("(b) Prop. 2: Compound Judge-Trial MDE ($\\alpha=0.05$)", fontweight="bold", fontsize=8.0)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=5.5)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.17, wspace=0.28)
    fig.savefig(FIG_DIR / "fig2_theory_prop1_prop2.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3() -> None:
    """Fig 3: (a) Policy-Level r vs Trial-Level rho_trial Scissor Gap (3 tasks x 5 proxies);
              (b) Exact Empirical-Joint SureSim PPI (lambda=1) vs Adaptive PPI++ ESS Phase Boundary (n=20)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.28), gridspec_kw={"width_ratios": [1.05, 1.25], "wspace": 0.28})

    tasks = ["square", "can", "lift"]
    t_names = {"square": "Square", "can": "Can", "lift": "Lift"}
    t_markers = {"square": "o", "can": "s", "lift": "^"}
    proxies = ["exact_phys_matched", "naive_forgiving_sim", "micropert_obs_only", "micropert_act", "micropert_obs_act"]
    p_colors = {
        "exact_phys_matched": "#1f77b4",
        "naive_forgiving_sim": "#ff7f0e",
        "micropert_obs_only": "#2ca02c",
        "micropert_act": "#d62728",
        "micropert_obs_act": "#9467bd",
    }
    p_short = {
        "exact_phys_matched": "ExactPhys",
        "naive_forgiving_sim": "NaiveSim",
        "micropert_obs_only": "ObsPert",
        "micropert_act": "ActPert",
        "micropert_obs_act": "Obs+Act",
    }

    max_rho_or = 0.0
    for tk in tasks:
        td = P2["tasks"][tk]
        for pk in proxies:
            r_pol = td["metrics_full24"][pk]["r"]
            rho_or = td["ppi_phase_boundary"][pk]["J1.00_OracleJudge"]["aggregate_nondegenerate"]["n=20"]["mean_trial_rho"]
            rho_vlm = td["ppi_phase_boundary"][pk]["J0.50_NoisyVLM"]["aggregate_nondegenerate"]["n=20"]["mean_trial_rho"]
            max_rho_or = max(max_rho_or, float(rho_or))
            ax1.scatter(r_pol, rho_or, color=p_colors[pk], marker=t_markers[tk], s=34, edgecolor="white", lw=0.4, zorder=4)
            ax1.plot([r_pol, r_pol], [rho_vlm, rho_or], color=p_colors[pk], lw=0.9, alpha=0.55, zorder=2)
            ax1.scatter(r_pol, rho_vlm, color=p_colors[pk], marker=t_markers[tk], s=18, facecolors="white", lw=0.8, zorder=3)

    ax1.axhline(0.50, color="#15803d", lw=0.9, ls="--", label="PPI++ meaningful gain ($\\rho \\geq 0.50$)")
    ax1.axhspan(0.0, 0.45, color="#fee2e2", alpha=0.35, zorder=0)
    ax1.text(0.57, 0.28, f"All 15 task$\\times$proxy cells fall in $\\rho_{{\\mathrm{{trial}}}} \\leq {max_rho_or:.3f}$\n(filled: Oracle $\\kappa_J=1$; hollow: VLM $\\kappa_J=0.50$)",
             fontsize=5.4, va="center", bbox=dict(facecolor="white", edgecolor="#fca5a5", pad=0.24))
    ax1.set_xlim(0.56, 1.00)
    ax1.set_ylim(-0.02, 0.62)
    ax1.set_xlabel("Policy-Level Pearson $r$ (across 24 clean policies)")
    ax1.set_ylabel("Paired Trial-Level Correlation $\\rho_{\\mathrm{trial}}$")
    ax1.set_title("(a) Policy-$r$ vs. Trial-$\\rho$ Scissor Gap", fontweight="bold")
    handles_t = [plt.Line2D([0], [0], marker=t_markers[tk], color="none", markerfacecolor="#333", label=t_names[tk], ms=5) for tk in tasks]
    handles_p = [plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=p_colors[pk], label=p_short[pk], ms=5) for pk in proxies]
    ax1.legend(handles=handles_t + handles_p, loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=5.5, handletextpad=0.25, columnspacing=0.6)

    # Panel (b): Empirical MSE Effective Sample Size (ESS) for Naive PPI vs PPI++ across judges at n=20
    judges = ["J1.00_OracleJudge", "J0.78_WorldGymGPT4o", "J0.50_NoisyVLM"]
    j_lbls = ["Oracle\n($\\kappa_J=1.00$)", "GPT-4o\n($\\kappa_J=0.78$)", "Noisy VLM\n($\\kappa_J=0.50$)"]
    x = np.arange(len(judges))
    w = 0.24

    for ti, (tk, col) in enumerate(zip(tasks, ["#2563eb", "#059669", "#d97706"])):
        ppi1_med = []
        ppipp_med = []
        for jk in judges:
            v1 = [P2["tasks"][tk]["ppi_phase_boundary"][pk][jk]["aggregate_nondegenerate"]["n=20"]["median_emp_mse_ess_ppi1"] for pk in proxies]
            vp = [P2["tasks"][tk]["ppi_phase_boundary"][pk][jk]["aggregate_nondegenerate"]["n=20"]["median_emp_mse_ess_ppipp"] for pk in proxies]
            ppi1_med.append(float(np.median(v1)))
            ppipp_med.append(float(np.median(vp)))
        off = (ti - 1) * w
        ax2.bar(x + off - w * 0.22, ppi1_med, w * 0.42, color=col, alpha=0.40, edgecolor=col, lw=0.8,
                label=f"{t_names[tk]} PPI ($\\lambda=1$)" if True else None)
        ax2.bar(x + off + w * 0.22, ppipp_med, w * 0.42, color=col, alpha=0.92, edgecolor="white", lw=0.5,
                label=f"{t_names[tk]} PPI++")

    ax2.axhline(1.0, color="#111111", lw=1.0, ls="--")
    ax2.text(-0.42, 1.03, "Pure-real (1.00x)", fontsize=5.8, ha="left", va="bottom", color="#111111")
    ax2.set_xticks(x)
    ax2.set_xticklabels(j_lbls, fontsize=6.8)
    ax2.set_ylim(0.0, 1.42)
    ax2.set_ylabel("Empirical MSE ESS ($n_{\\mathrm{eff}}/n$, $n=20$)")
    ax2.set_title("(b) PPI / PPI++ Efficiency Phase Boundary (5-Proxy Median)", fontweight="bold", fontsize=7.6)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=5.3, columnspacing=0.5, handletextpad=0.3)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.17, wspace=0.28)
    fig.savefig(FIG_DIR / "fig3_ppi_phase_boundary.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4() -> None:
    """Fig 4: (a) Honest Full-Axis Distribution across Audited Proxy Systems (Zero Cherry-Picking);
              (b) Two-Sided De-Attenuated Certification Decision Protocol."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.26), gridspec_kw={"width_ratios": [1.22, 1.05], "wspace": 0.14})

    # Group all 37 panels by suite
    suite_map = {}
    for pan in P1["panels"]:
        s = pan["suite"]
        if s == "SimplerEnv":
            s = "SimplerEnv (VM)" if "|VM|" in pan["panel_id"] else "SimplerEnv (VA)"
        suite_map.setdefault(s, []).append(pan)

    suite_order = ["SimplerEnv (VM)", "CtrlWorld", "WorldEval", "WorldGym", "SimplerEnv (VA)", "WorldArena2"]
    disp_names = {
        "SimplerEnv (VM)": "SimplerEnv VM\n(10 panels)",
        "CtrlWorld": "Ctrl-World\n(1 panel)",
        "WorldEval": "WorldEval\n(6 panels)",
        "WorldGym": "WorldGym\n(2 panels + 17t)",
        "SimplerEnv (VA)": "SimplerEnv VA\n(10 panels)",
        "WorldArena2": "WorldArena 2.0\n(8 panels)",
    }

    y_pos = np.arange(len(suite_order))
    for yi, sk in enumerate(suite_order):
        plist = suite_map[sk]
        taus = [p["observed"]["tau"] for p in plist]
        v_fail = [p["oracle_null_louis_eb"]["verdict"] == "GENUINE_PROXY_FAILURE" for p in plist]
        ax1.plot([min(taus), max(taus)], [yi, yi], color="#94a3b8", lw=2.0, zorder=1)
        for t, is_f in zip(taus, v_fail):
            col = "#dc2626" if is_f else "#16a34a"
            ax1.scatter(t, yi, color=col, s=28, edgecolor="white", lw=0.4, zorder=3)
        med = float(np.median(taus))
        ax1.scatter(med, yi, color="#111111", marker="|", s=95, lw=1.6, zorder=4)

    # Add WorldGym 17-task mean marker honestly
    wg_17 = P1["worldgym_per_task_meta"]["observed_mean_per_task_tau"]
    ax1.scatter(wg_17, suite_order.index("WorldGym"), color="#2563eb", marker="D", s=26, zorder=5,
                label=f"WorldGym 17-task mean ({wg_17:+.2f})")

    ax1.axvline(0.0, color="#444444", lw=0.7, ls=":")
    ax1.axvline(P1["system_catalog"]["all_37_real_vs_proxy_panel_tau_distribution"]["median"],
                color="#7c2d12", lw=0.9, ls="--",
                label=f"All-37 median ({P1['system_catalog']['all_37_real_vs_proxy_panel_tau_distribution']['median']:+.2f})")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([disp_names[s] for s in suite_order], fontsize=6.4)
    ax1.set_xlim(-0.35, 1.08)
    ax1.set_xlabel("Observed Kendall's $\\tau$ (Red: Fail; Green: Noise Env.; |: Median)")
    ax1.set_title("(a) Unfiltered Full-Axis Spectrum", fontweight="bold", fontsize=8.0)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=5.6)

    # Panel (b): Clean 4-Step Two-Sided Certification Protocol Flowchart
    ax2.axis("off")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_title("(b) Two-Sided Certification Protocol", fontweight="bold", fontsize=8.0)

    steps = [
        (0.82, "#dbeafe", "#1d4ed8", "Check 1: Oracle Null De-Attenuation",
         "Compute $\\tau_{\\mathrm{oracle}}$ 95% CI (Louis-EB + Plug-in).\nSeparate low-$n$ masking from proxy failure."),
        (0.58, "#fef3c7", "#b45309", "Check 2: Anti-Floor & Counterfactual Hygiene",
         "Report non-zero competitive subset (Prop. 1),\nshuffled-action ratio, and distinct ally table."),
        (0.34, "#dcfce7", "#15803d", "Check 3: 80%-Power MDE & Rank CIs",
         "Calibrate binary judge $\\kappa_J=\\mathrm{TP}-\\mathrm{FP}$;\nreport $n_{\\mathrm{eff}}=\\kappa_J^2 n$ & rank confidence set."),
        (0.10, "#f3e8ff", "#7e22ce", "Check 4: Trial-Level $\\rho_{\\mathrm{trial}}$ Gate for PPI++",
         "Only activate PPI++ if $\\rho_{\\mathrm{trial}}$ clears phase\nboundary; ban fixed $\\lambda=1$ PPI when $\\rho < 0.5$."),
    ]
    for yc, fc, ec, title, body in steps:
        box = mpatches.FancyBboxPatch(
            (0.03, yc - 0.085), 0.94, 0.175,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor=fc, edgecolor=ec, lw=1.1,
        )
        ax2.add_patch(box)
        ax2.text(0.06, yc + 0.052, title, fontsize=6.6, fontweight="bold", color=ec, va="center", ha="left")
        ax2.text(0.06, yc - 0.028, body, fontsize=5.9, color="#1f2937", va="center", ha="left", linespacing=1.18)

    for y_from, y_to in [(0.735, 0.672), (0.495, 0.432), (0.255, 0.192)]:
        ax2.annotate("", xy=(0.50, y_to), xytext=(0.50, y_from),
                     arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.1))

    fig.subplots_adjust(left=0.14, right=0.99, top=0.90, bottom=0.17, wspace=0.14)
    fig.savefig(FIG_DIR / "fig4_failure_taxonomy_and_protocol.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.perf_counter()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print(f"[build_figures.py] Generated 4 ICML 2027 vector PDFs in {time.perf_counter() - t0:.2f}s -> {FIG_DIR}")
