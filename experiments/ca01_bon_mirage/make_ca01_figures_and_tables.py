#!/usr/bin/env python3
"""
Single-Source-of-Truth Table & Figure Builder for C-A1 (The Best-of-N Mirage).
Strict PLAYBOOK Gate 4 compliance: every number in tables & figures is computed directly
from atomic BOM-free JSON files in results/.

Works in two modes:
  - 0-GPU Mode (available immediately): generates Table 1 (8-paper TTS protocol audit)
    and Figure 1 (Theorem 2 Analytical CNI Envelope calibrated on P90 Pi0.5 & P91 Pi0).
  - Full Mode (auto-activated once p99_ca01_bon_mirage_pi05.json / pi0.json exist):
    additionally generates Table 2 (Closed-Loop 3D CNI Decomposition), Figure 2 (Pass@k curves),
    and Figure 3 (Action-Selection vs Continuation-Variance Phase Diagram).
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List

import numpy as np

EXP_DIR = pathlib.Path(__file__).resolve().parent
RES_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "figures"
TAB_DIR = EXP_DIR / "tables"


def build_table1_protocol_audit(audit: Dict[str, Any]) -> str:
    rows = audit["literature_audit_table"]
    lines = [
        "# Table 1: Forensic Protocol Audit of 2025–2026 Robotics Test-Time Scaling Literature",
        "",
        "| Paper | Venue / Status | Indep. Cont. Oracle? | CRN-Locked Cont.? | Clone Control? | CNI Risk |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        indep = "Yes" if r["uses_independent_continuation_for_oracle"] else "No"
        crn = "Yes" if r["locks_crn_downstream_noise"] else "**No**"
        cln = "Yes" if r["reports_identical_clone_baseline"] else "**No**"
        lines.append(
            f"| {r['short_name']} | {r['venue_status']} | {indep} | {crn} | {cln} | **{r['cni_confounding_risk']}** |"
        )
    s = audit["literature_protocol_summary"]
    lines += [
        "",
        f"> **Headline**: {s['headline_finding']}",
    ]
    return "\n".join(lines) + "\n"


def plot_fig1_theorem2_envelope(audit: Dict[str, Any]) -> pathlib.Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=180)

    # Panel A: Theorem 2 f_N(q) = 1 - (1-q)^N - q (exact fake headroom from ZERO action diversity)
    ax = axes[0]
    q = np.linspace(0.0, 1.0, 400)
    for N, col in [(2, "#4C78A8"), (4, "#F58518"), (8, "#E45756"), (16, "#72B7B2")]:
        f_q = 100.0 * (1.0 - (1.0 - q) ** N - q)
        q_star = 1.0 - N ** (-1.0 / (N - 1.0))
        y_star = 100.0 * (1.0 - (1.0 - q_star) ** N - q_star)
        ax.plot(q * 100.0, f_q, label=f"N={N} (peak +{y_star:.1f} pp @ q={q_star*100:.0f}%)", color=col, lw=2.2)
        ax.scatter([q_star * 100.0], [y_star], color=col, s=26, zorder=5)
    ax.axvline(43.0, color="#333333", ls="--", lw=1.1, alpha=0.7)
    ax.text(44.2, 5.0, "Pi0.5 MT50\n(43.0%)", fontsize=8, color="#333333")
    ax.axvline(66.0, color="#666666", ls=":", lw=1.1, alpha=0.7)
    ax.text(67.2, 5.0, "Pi0 MT50\n(66.0%)", fontsize=8, color="#555555")
    ax.set_xlabel("Per-State Continuation Success Probability q(s, a) [%]")
    ax.set_ylabel("Identical-Clone Fake Headroom Delta_clone(N) [pp]")
    ax.set_title("(a) Theorem 2: Exact Zero-Diversity Mirage f_N(q)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right", frameon=True)

    # Panel B: Beta-heterogeneity CNI envelope calibrated on real P90 Pi0.5 (43.0%) & P91 Pi0 (66.0%)
    ax2 = axes[1]
    emp = audit["empirical_p90_p91_cni_landscape"]
    kappas = [
        ("k=0.01\n(Det. s0)", "deterministic_limit_k0.01"),
        ("k=0.5\n(Strong s0)", "strong_s0_dominance_k0.5"),
        ("k=2.0\n(Mixed)", "mixed_regime_k2.0"),
        ("k=5.0\n(Stoch.)", "moderate_stochasticity_k5.0"),
        ("k=inf\n(Homog.)", "homogeneous_upper_bound_kinf"),
    ]
    x = np.arange(len(kappas))
    w = 0.36
    y_pi05 = [emp["pi05_mt50_p90"]["analytical_cni_envelope"]["by_kappa"][k]["N=8"]["delta_clone_pp"] for _, k in kappas]
    y_pi0 = [emp["pi0_mt50_p91"]["analytical_cni_envelope"]["by_kappa"][k]["N=8"]["delta_clone_pp"] for _, k in kappas]
    b1 = ax2.bar(x - w / 2, y_pi05, width=w, label="Pi0.5 MT50 (base 43.0%, N=8)", color="#E45756")
    b2 = ax2.bar(x + w / 2, y_pi0, width=w, label="Pi0 MT50 (base 66.0%, N=8)", color="#4C78A8")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"+{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _ in kappas], fontsize=8)
    ax2.set_ylabel("Expected Identical-Clone Mirage Delta_clone(8) [pp]")
    ax2.set_title("(b) Veto-7 Bifurcation: s0-Determinism vs Continuation Noise")
    ax2.set_ylim(0, max(y_pi05) * 1.18)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8, loc="upper left", frameon=True)

    fig.tight_layout()
    out_png = FIG_DIR / "fig1_theorem2_cni_envelope.png"
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def build_gpu_results_artifacts() -> List[str]:
    generated: List[str] = []
    gpu_files = sorted(RES_DIR.glob("p99_ca01_bon_mirage_*.json")) + sorted(
        RES_DIR.glob("p103_ca01_bon_mirage_*.json")
    )
    if not gpu_files:
        return generated

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    md_lines = [
        "# Table 2: Closed-Loop 3D Best-of-N Continuation-Noise Decomposition (MetaWorld-MT50 & LIBERO, Strict FP32)",
        "",
        "| Benchmark / Backbone | Fork t* | States (n) | Vanilla N=1 | Naive Oracle N=8 | Identical-Clone N=8 (Fake) | CRN-Locked N=8 | Det-Cont N=8 | Medoid-CRN | Delta_obs | Delta_clone | Delta_CRN | rho_mirage | Clone vs Van p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    fig, axes = plt.subplots(1, len(gpu_files), figsize=(5.8 * len(gpu_files), 4.4), dpi=180, squeeze=False)
    phase_points: List[Dict[str, Any]] = []
    for idx, fp in enumerate(gpu_files):
        d = json.loads(fp.read_text(encoding="utf-8"))
        cfg = d.get("config", {})
        is_libero = "suite" in cfg
        label_name = f"LIBERO-{cfg['suite'].replace('libero_', '')} (Pi0.5)" if is_libero else f"MT50 ({cfg.get('backbone', 'unknown').upper()})"
        replan_k = int(cfg.get("replan_steps", 10 if is_libero else 5))
        for fk, sm in sorted(d.get("summaries_by_fork", {}).items(), key=lambda kv: int(kv[0])):
            blk = sm.get("all_states", {})
            if not blk or blk.get("n", 0) == 0:
                continue
            sr = blk["sr_pct"]
            dec = blk["decomposition_pp"]
            rat = blk["ratios"]
            pt = blk["paired_tests"]
            md_lines.append(
                f"| {label_name} | replan={fk} (t*={int(fk)*replan_k}) | {blk['n']} | {sr['vanilla_n1']:.1f}% | "
                f"{sr['naive_oracle_n8']:.1f}% | **{sr['identical_clone_n8']:.1f}%** | "
                f"{sr['crn_locked_n8']:.1f}% | {sr['det_cont_oracle_n8']:.1f}% | "
                f"{sr.get('centroid_selector_crn', 0.0):.1f}% | "
                f"+{dec['delta_obs_naive_vs_van']:.1f} | **+{dec['delta_clone_mirage_vs_van']:.1f}** | "
                f"+{dec['delta_crn_locked_vs_van']:.1f} | **{100*rat['rho_mirage_cni_over_obs']:.1f}%** | "
                f"{pt['clone_vs_vanilla']['mcnemar_p']:.4g} |"
            )
            phase_points.append({
                "label": f"{label_name}\nt*={int(fk)*replan_k}",
                "rho_mirage_pct": 100.0 * rat["rho_mirage_cni_over_obs"],
                "delta_crn_pp": dec["delta_crn_locked_vs_van"],
                "delta_clone_pp": dec["delta_clone_mirage_vs_van"],
                "delta_obs_pp": dec["delta_obs_naive_vs_van"],
                "gamma_clone_pct": 100.0 * rat.get("gamma_clone_over_obs", 0.0),
            })

        # Plot Pass@k for t*=0
        ax = axes[0][idx]
        sm0 = d.get("summaries_by_fork", {}).get("0", {}).get("all_states", {})
        if sm0 and "pass_at_k_pct" in sm0:
            pk = sm0["pass_at_k_pct"]
            ks = [int(k.split("=")[1]) for k in pk["naive_oracle"].keys()]
            for arm_k, lbl, col, ls in [
                ("naive_oracle", "Naive Indep. Oracle (Reported)", "#E45756", "-"),
                ("identical_clone", "Identical-Clone (ZERO Diversity!)", "#F58518", "--"),
                ("crn_locked", "CRN-Locked Oracle (Causal)", "#4C78A8", "-"),
                ("det_cont", "Deterministic-Cont Oracle (z=0)", "#54A24B", "-."),
            ]:
                ys = [pk[arm_k][f"k={k}"] for k in ks]
                ax.plot(ks, ys, marker="o", lw=2.2, ls=ls, color=col, label=lbl)
            ax.set_xscale("log", base=2)
            ax.set_xticks(ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.set_xlabel("Candidate Budget N")
            ax.set_ylabel("Closed-Loop Pass@N [%]")
            ax.set_title(f"{label_name} (t*=0, n={sm0['n']}, Strict FP32)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, loc="lower right")

    TAB_DIR.mkdir(parents=True, exist_ok=True)
    t2_path = TAB_DIR / "table2_closed_loop_cni.md"
    t2_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    generated.append(str(t2_path))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    f2_path = FIG_DIR / "fig2_closed_loop_passk_mirage.png"
    fig.tight_layout()
    fig.savefig(f2_path)
    plt.close(fig)
    generated.append(str(f2_path))

    # Figure 3: Theorem 4 Two-Regime Phase Diagram & Headroom Decomposition Bar Chart
    if phase_points:
        fig3, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=180)
        x = np.arange(len(phase_points))
        d_crn = [p["delta_crn_pp"] for p in phase_points]
        d_cni = [max(0.0, p["delta_obs_pp"] - p["delta_crn_pp"]) for p in phase_points]
        d_cln = [p["delta_clone_pp"] for p in phase_points]
        ax_l.bar(x, d_crn, width=0.55, label="True CRN-Locked Action Headroom (Delta_CRN)", color="#4C78A8")
        ax_l.bar(x, d_cni, bottom=d_crn, width=0.55, label="Continuation-Noise Inflation (Delta_CNI)", color="#E45756", alpha=0.85)
        ax_l.scatter(x, d_cln, color="#F58518", marker="D", s=65, zorder=5, label="Identical-Clone Mirage (Delta_clone)")
        ax_l.set_xticks(x)
        ax_l.set_xticklabels([p["label"] for p in phase_points], fontsize=8)
        top_y = max([p["delta_obs_pp"] for p in phase_points] + [20.0])
        ax_l.set_ylim(0, top_y * 1.32)
        ax_l.set_ylabel("Closed-Loop Headroom over Vanilla N=1 [pp]")
        ax_l.set_title("(a) Stacked Headroom Decomposition: Exploitable vs Mirage")
        ax_l.grid(axis="y", alpha=0.25)
        ax_l.legend(fontsize=7.8, loc="upper left")

        min_rho = min([p["rho_mirage_pct"] for p in phase_points] + [0.0])
        x_lo = min(-10.0, min_rho - 15.0)
        ax_r.axvspan(40, 112, color="#E45756", alpha=0.08, label="Continuation-Variance-Limited (rho >= 40%)")
        ax_r.axvspan(x_lo, 30, color="#4C78A8", alpha=0.08, label="Action-Selection-Limited (rho <= 30%)")
        ax_r.axvline(0.0, color="#718096", ls=":", lw=1.0, alpha=0.6)
        for p in phase_points:
            rx, ry = p["rho_mirage_pct"], p["delta_crn_pp"]
            ax_r.scatter(rx, ry, s=95, color="#2D3748", zorder=5)
            dx = -78 if rx > 75 else 6
            ax_r.annotate(p["label"].replace("\n", " "), (rx, ry), textcoords="offset points", xytext=(dx, 5), fontsize=7.8)
        ax_r.set_xlim(x_lo, 112)
        ax_r.set_xlabel("Mirage Fraction rho_mirage = Delta_CNI / Delta_obs [%]")
        ax_r.set_ylabel("Exploitable CRN-Locked Headroom Delta_CRN [pp]")
        ax_r.set_title("(b) Theorem 4 Two-Regime Phase Diagram")
        ax_r.grid(alpha=0.25)
        ax_r.legend(fontsize=7.6, loc="lower left")

        f3_path = FIG_DIR / "fig3_phase_diagram_and_efficiency.png"
        fig3.tight_layout()
        fig3.savefig(f3_path)
        plt.close(fig3)
        generated.append(str(f3_path))
    return generated


def main() -> None:
    audit_path = RES_DIR / "ca01_0gpu_protocol_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    t1_path = TAB_DIR / "table1_protocol_audit.md"
    t1_path.write_text(build_table1_protocol_audit(audit), encoding="utf-8")
    f1_path = plot_fig1_theorem2_envelope(audit)
    gpu_gen = build_gpu_results_artifacts()
    print("Generated Table 1:", t1_path)
    print("Generated Figure 1:", f1_path)
    if gpu_gen:
        print("Generated GPU artifacts:", gpu_gen)
    else:
        print("No GPU JSONs synced locally yet; 0-GPU artifacts complete.")


if __name__ == "__main__":
    main()
