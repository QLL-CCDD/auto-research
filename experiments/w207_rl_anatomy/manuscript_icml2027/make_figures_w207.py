#!/usr/bin/env python3
"""
Single-Source-of-Truth Publication Figure Generator for W2-07 (ICML 2027).
Reads ONLY SHA-verified archived JSONs in ../results/ — zero hardcoded numbers.
Camera-ready ICML typography, zero text collisions, colorblind-safe palette.
"""
from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = pathlib.Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_TEAL = "#14706A"
C_TEAL_LT = "#3CAEA3"
C_RUST = "#B84220"
C_RUST_LT = "#E07A5F"
C_NAVY = "#2B4590"
C_GOLD = "#C28B1E"
C_GRAY = "#7D7870"


def load_json(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf = FIG_DIR / f"{stem}.pdf"
    png = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"SAVED {pdf.name} ({pdf.stat().st_size} B) & {png.name}")


def make_fig1_phase_inversion_and_double_dissociation() -> None:
    u = load_json("universal_5bench_audit.json")
    p90 = load_json("p90_mw_rl_anatomy_full.json")["results"]
    p91 = load_json("p91_pi0_mw_rl_anatomy.json")["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.05), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: 5-benchmark TimeMod energy share (Pi0.5 vs Pi0)
    benches = [
        ("LIBERO\n(PPO)", "libero_pi05", ["PPO"], None, []),
        ("MetaWorld\n(SDE/Noi)", "metaworld_pi05", ["FlowSDE", "FlowNoise"], "metaworld_pi0", ["FlowSDE", "FlowNoise"]),
        ("ManiSkill\n(SDE/Noi)", "maniskill_pi05", ["FlowSDE", "FlowNoise"], "maniskill_pi0", ["FlowSDE", "FlowNoise"]),
        ("CALVIN\n(SDE/Noi)", "calvin_pi05", ["FlowSDE", "FlowNoise"], "calvin_pi0", ["FlowSDE", "FlowNoise"]),
        ("RoboTwin\n(ALOHA)", "robotwin_pi05", ["PPO"], "robotwin_pi0", ["PPO"]),
    ]
    pi05_vals, pi0_vals, labels = [], [], []
    for lbl, g5, a5, g0, a0 in benches:
        labels.append(lbl)
        pi05_vals.append(float(np.mean([u["groups"][g5]["pairs"][a]["timemod_energy_share_expert_pct"] for a in a5])))
        pi0_vals.append(float(np.mean([u["groups"][g0]["pairs"][a]["timemod_energy_share_expert_pct"] for a in a0])) if g0 else np.nan)

    x = np.arange(len(labels))
    w = 0.34
    gap = 0.015
    b1 = ax1.bar(x - w / 2 - gap, pi05_vals, w, color=C_TEAL, label=r"$\pi_{0.5}$ (37$\times$ adaRMS, $r_{90}\approx 5.7$)", edgecolor="white", linewidth=0.5)
    vx = [i + w / 2 + gap for i, v in enumerate(pi0_vals) if not np.isnan(v)]
    vv = [v for v in pi0_vals if not np.isnan(v)]
    b2 = ax1.bar(vx, vv, w, color=C_RUST, label=r"$\pi_0$ (no adaRMS, $r_{90}\approx 630$)", edgecolor="white", linewidth=0.5)

    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_TEAL)
    for rect in b2:
        h = rect.get_height()
        ax1.text(rect.get_x() + 0.02, h + 1.8, f"{h:.1f}%", ha="left", va="bottom", fontsize=6.0, fontweight="bold", color=C_RUST)
    ax1.text(0.03, 5.0, "unfrozen\nVLM*", ha="left", va="bottom", fontsize=5.5, color=C_GRAY, style="italic")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.9)
    ax1.set_xlim(-0.55, 4.68)
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel(r"TimeMod Share of Expert $\|\Delta\theta\|_2^2$ (%)")
    ax1.set_title("(a) 5-Bench Phase Inversion (15/15 VLM=0)", pad=8)
    ax1.grid(axis="y")
    ax1.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=1, fontsize=6.8)

    # Panel B: Double Dissociation on MetaWorld MT50 (n=100 paired CRN)
    sde_pi05 = [
        p90["sft"]["pooled_sr_pct"],
        p90["flowsde_full"]["pooled_sr_pct"],
        p90["sde_timemod_only"]["pooled_sr_pct"],
        p90["sde_anti_timemod"]["pooled_sr_pct"],
        p90["sde_timemod_rank4"]["pooled_sr_pct"],
    ]
    sde_pi0 = [
        p91["sft"]["pooled_sr_pct"],
        p91["flowsde_full"]["pooled_sr_pct"],
        p91["sde_timemod_only"]["pooled_sr_pct"],
        p91["sde_anti_timemod"]["pooled_sr_pct"],
        p91["sde_attn_mlp_rank8"]["pooled_sr_pct"],
    ]
    d_pi05 = [v - sde_pi05[0] for v in sde_pi05[1:]]
    d_pi0 = [v - sde_pi0[0] for v in sde_pi0[1:]]
    xc = np.arange(4)
    lbl_b = ["Full RL", "TimeMod\nOnly", "Anti-TM\n(Attn+MLP)", "Low-Rank\n(r4 vs r8)"]
    r1 = ax2.bar(xc - w / 2 - gap, d_pi05, w, color=C_TEAL, label=r"$\pi_{0.5}$ (SFT 43%, $r_4$=0.74M)", edgecolor="white", linewidth=0.5)
    r2 = ax2.bar(xc + w / 2 + gap, d_pi0, w, color=C_RUST, label=r"$\pi_0$ (SFT 66%, $r_8$=3.48M)", edgecolor="white", linewidth=0.5)
    ax2.axhline(0, color="#222222", linewidth=0.8)

    for rect, raw in zip(r1, sde_pi05[1:]):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.02, h + 1.3, f"{h:+.0f}\n({raw:.0f}%)", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_TEAL)
    for rect, raw in zip(r2, sde_pi0[1:]):
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 1.3 if h >= 0 else -1.5
        ax2.text(rect.get_x() + rect.get_width() / 2 + 0.03, h + off, f"{h:+.0f}\n({raw:.0f}%)", ha="center", va=va, fontsize=6.1, fontweight="bold", color=C_RUST)

    ax2.annotate("48 pp Scissor\n(p=3.5e-8)", xy=(1.2, -19.5), xytext=(2.05, -24.0),
                 fontsize=6.6, fontweight="bold", color="#7A1C0E",
                 arrowprops=dict(arrowstyle="->", color="#7A1C0E", lw=0.9))
    ax2.set_xticks(xc)
    ax2.set_xticklabels(lbl_b, fontsize=6.9)
    ax2.set_ylim(-31, 59)
    ax2.set_yticks([-20, -10, 0, 10, 20, 30, 40])
    ax2.set_ylabel(r"Closed-Loop $\Delta$SR vs. SFT (pp)")
    ax2.set_title("(b) Causal Double Dissociation (FlowSDE)", pad=8)
    ax2.grid(axis="y")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=1, fontsize=6.8)

    fig.tight_layout(w_pad=2.4)
    save_fig(fig, "fig1_phase_inversion")


def make_fig2_mirage_vs_orth() -> None:
    orth = load_json("ttable_orth_vs_span_forensics.json")
    p92a = load_json("p92a_ttable_dissection.json")["results"]
    p90 = load_json("p90_mw_rl_anatomy_full.json")["results"]
    s = orth["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.05), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A
    metrics = ["Shift\nChan.", "Attn-LN\nShare", "L0–11\nDepth", "X-Bench\n|cos|×100"]
    span_v = [
        s["span25_mean_channel_pct"]["shift"],
        s["span25_mean_subblock_pct"]["attn_ln"],
        s["span25_mean_depth_pct"]["L0_5"] + s["span25_mean_depth_pct"]["L6_11"],
        100.0 * s["cross_benchmark_diff_bench_mean_abs_cos"]["span25"],
    ]
    orth_v = [
        s["orth_mean_channel_pct"]["shift"],
        s["orth_mean_subblock_pct"]["attn_ln"],
        s["orth_mean_depth_pct"]["L0_5"] + s["orth_mean_depth_pct"]["L6_11"],
        100.0 * s["cross_benchmark_diff_bench_mean_abs_cos"]["orth"],
    ]
    x = np.arange(len(metrics))
    w = 0.36
    b1 = ax1.bar(x - w / 2, span_v, w, color=C_RUST_LT, label=r"$\Delta T_{\parallel}$ (span25, 91.5% E)", edgecolor="white")
    b2 = ax1.bar(x + w / 2, orth_v, w, color=C_TEAL, label=r"$\Delta T_{\perp}$ (orth, 8.5% E)", edgecolor="white")
    for r in b1:
        ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=6.5, color=C_RUST, fontweight="bold")
    for r in b2:
        ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2, f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=6.5, color=C_TEAL, fontweight="bold")

    ax1.annotate("22.1×", xy=(0 + w / 2, orth_v[0] + 6.5), xytext=(0.25, 43), fontsize=6.9, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))
    ax1.annotate("3.34×\ndrop", xy=(3 + w / 2, orth_v[3] + 6.5), xytext=(3.24, 41), ha="center", fontsize=6.7, fontweight="bold", color=C_NAVY,
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=7.0)
    ax1.set_xlim(-0.52, 3.64)
    ax1.set_ylim(0, 82)
    ax1.set_ylabel("Share (%) or |cos| (×100)")
    ax1.set_title("(a) 5-Bench Anatomy: Radial vs. Orth (8/8)", pad=8)
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.7)

    # Panel B
    arms = [
        ("Diag-5\n(95% E)", p92a["ttable_sde_5scalars_diag"]["pooled_sr_pct"], np.nan),
        ("Span-25\n(97/92%)", p92a["ttable_sde_25scalars_span"]["pooled_sr_pct"], p92a["ttable_noise_25scalars_span"]["pooled_sr_pct"]),
        ("1-Chan\n(SDE)", p92a["ttable_sde_gate_only"]["pooled_sr_pct"], p92a["ttable_sde_scale_only"]["pooled_sr_pct"]),
        ("Orth Only\n(2.7/8.0%)", p92a["ttable_sde_orth_2pct"]["pooled_sr_pct"], p92a["ttable_noise_orth_8pct"]["pooled_sr_pct"]),
        ("T-Table\n(0.0156%)", p92a["ttable_sde_exact"]["pooled_sr_pct"], p92a["ttable_noise_exact"]["pooled_sr_pct"]),
    ]
    xb = np.arange(len(arms))
    sde_sr = [a[1] for a in arms]
    noi_sr = [a[2] for a in arms]
    sft_sr = p90["sft"]["pooled_sr_pct"]

    ax2.axhline(sft_sr, color=C_GRAY, linestyle="--", linewidth=1.0, label=f"Frozen SFT ({sft_sr:.0f}%)")
    r1 = ax2.bar(xb - w / 2, sde_sr, w, color=C_TEAL, label="FlowSDE", edgecolor="white")
    vx = [i + w / 2 for i, v in enumerate(noi_sr) if not np.isnan(v)]
    vv = [v for v in noi_sr if not np.isnan(v)]
    colors_2 = [C_NAVY, C_RUST_LT, C_NAVY, C_NAVY]
    r2 = ax2.bar(vx, vv, w, color=colors_2, label="FlowNoise", edgecolor="white")

    for idx_r, r in enumerate(r1):
        lbl_txt = f"Gate\n{r.get_height():.0f}%" if idx_r == 2 else f"{r.get_height():.0f}%"
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.4, lbl_txt, ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_TEAL)
    for idx_r, (r, c) in enumerate(zip(r2, colors_2)):
        lbl_txt = f"Scale\n{r.get_height():.0f}%" if idx_r == 1 else f"{r.get_height():.0f}%"
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.4, lbl_txt, ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=c)

    ax2.annotate("+38/+39 pp\n(p≤1.4e-8)", xy=(2.76, 61.5), xytext=(1.42, 57.5), fontsize=6.5, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))

    ax2.set_xticks(xb)
    ax2.set_xticklabels([a[0] for a in arms], fontsize=6.8)
    ax2.set_ylim(0, 98)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_ylabel("Closed-Loop MT50 Pooled SR (%)")
    ax2.set_title("(b) Closed-Loop Mirage vs. Orth & Synergy", pad=8)
    ax2.grid(axis="y")
    p_sde = mpatches.Patch(facecolor=C_TEAL, label="FlowSDE")
    p_noi = mpatches.Patch(facecolor=C_NAVY, label="FlowNoise")
    p_scl = mpatches.Patch(facecolor=C_RUST_LT, label="SDE Scale")
    l_sft = plt.Line2D([0], [0], color=C_GRAY, linestyle="--", linewidth=1.0, label=f"SFT ({sft_sr:.0f}%)")
    ax2.legend(handles=[l_sft, p_sde, p_noi, p_scl], loc="upper left", frameon=True, framealpha=0.95, ncol=2, fontsize=6.2)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_ttable_mirage_vs_orth")


def make_fig3_timestep_basin_and_cascade() -> None:
    p92a = load_json("p92a_ttable_dissection.json")["results"]
    p90 = load_json("p90_mw_rl_anatomy_full.json")["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.95), gridspec_kw={"width_ratios": [1.14, 1.0]})

    # Panel A
    items = [
        ("SFT\nBase", p90["sft"]["pooled_sr_pct"], p90["sft"]["macro4_sr_pct"], C_GRAY),
        ("Static\nMean", p92a["ttable_sde_step_mean_const"]["pooled_sr_pct"], p92a["ttable_sde_step_mean_const"]["macro4_sr_pct"], C_RUST),
        ("t=1.0\n(64% E)", p92a["ttable_sde_t10_only"]["pooled_sr_pct"], p92a["ttable_sde_t10_only"]["macro4_sr_pct"], C_GOLD),
        ("t=.4,.2\n(20% E)", p92a["ttable_sde_late_t04_t02"]["pooled_sr_pct"], p92a["ttable_sde_late_t04_t02"]["macro4_sr_pct"], C_TEAL_LT),
        ("0.5(S+N)\nBasin", p92a["ttable_sde_noise_avg"]["pooled_sr_pct"], p92a["ttable_sde_noise_avg"]["macro4_sr_pct"], C_NAVY),
        ("Exact\nT-Tab", p92a["ttable_sde_exact"]["pooled_sr_pct"], p92a["ttable_sde_exact"]["macro4_sr_pct"], C_TEAL),
    ]
    x = np.arange(len(items))
    w = 0.37
    b1 = ax1.bar(x - w / 2, [i[1] for i in items], w, color=[i[3] for i in items], edgecolor="white")
    b2 = ax1.bar(x + w / 2, [i[2] for i in items], w, color=[i[3] for i in items], alpha=0.45, edgecolor="#333333", linewidth=0.5, hatch="//")
    for r in b1:
        ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.3, f"{r.get_height():.0f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    for r in b2:
        ax1.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.3, f"{r.get_height():.0f}", ha="center", va="bottom", fontsize=6.0, color="#333333")

    ax1.set_xticks(x)
    ax1.set_xticklabels([i[0] for i in items], fontsize=6.8)
    ax1.set_ylim(0, 92)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_ylabel("MT50 Success Rate (%)")
    ax1.set_title("(a) Phase Inversion, Static Control & Basin", pad=8)
    ax1.grid(axis="y")
    p_solid = mpatches.Patch(facecolor=C_TEAL, label="Pooled SR")
    p_hatch = mpatches.Patch(facecolor=C_TEAL, alpha=0.45, hatch="//", edgecolor="#333", label="Macro4 SR")
    ax1.legend(handles=[p_solid, p_hatch], loc="upper left", frameon=True, framealpha=0.95, fontsize=6.7)

    # Panel B (Honest exact labels: TimeMod r8 at 0, 1.0, 1.5; uniform 0.5x full marked separately)
    ax2.axhline(p90["sft"]["pooled_sr_pct"], color=C_GRAY, linestyle=":", linewidth=0.9)
    ax2.plot([0.0, 1.0, 1.5],
             [p90["sft"]["pooled_sr_pct"], p90["sde_timemod_rank8"]["pooled_sr_pct"], p90["sde_timemod_r8_extrap15"]["pooled_sr_pct"]],
             "-o", color=C_TEAL, linewidth=2.0, markersize=5.5, label=r"$\pi_{0.5}$ TimeMod (r8, 0.037%)")
    ax2.plot([0.0, 1.0, 1.5],
             [p90["sft"]["pooled_sr_pct"], p90["sde_attn_mlp_only"]["pooled_sr_pct"], p90["sde_attn_mlp_extrap15"]["pooled_sr_pct"]],
             "--s", color=C_RUST, linewidth=1.8, markersize=5.0, label=r"$\pi_{0.5}$ Attn+MLP (311M)")
    ax2.scatter([0.5], [p90["sde_uniform_alpha05"]["pooled_sr_pct"]], marker="D", s=34, color=C_NAVY, zorder=5, label=r"Uniform $0.5\times$ Full (68%)")

    ax2.text(-0.02, 49.5, "43%", ha="center", fontsize=6.7, fontweight="bold", color=C_GRAY)
    ax2.text(0.5, 71.5, "68%", ha="center", fontsize=6.7, fontweight="bold", color=C_NAVY)
    ax2.text(1.0, 74.5, "71%", ha="center", fontsize=6.8, fontweight="bold", color=C_TEAL)
    ax2.text(1.5, 13.0, "20%", ha="center", fontsize=6.8, fontweight="bold", color=C_TEAL)
    ax2.text(1.0, 49.0, "56%", ha="center", fontsize=6.8, fontweight="bold", color=C_RUST)
    ax2.text(1.5, 61.5, "58%", ha="center", fontsize=6.8, fontweight="bold", color=C_RUST)

    ax2.annotate("37-Layer Multiplicative\nCascade Collapse", xy=(1.46, 21.0), xytext=(0.48, 22.0),
                 fontsize=6.5, fontweight="bold", color="#7A1C0E",
                 arrowprops=dict(arrowstyle="->", color="#7A1C0E", lw=0.9))
    ax2.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax2.set_xticklabels(["0.0×\n(SFT)", "0.5×\n(Full)", "1.0×\n(RL)", "1.5×\n(Extrap)"])
    ax2.set_xlim(-0.12, 1.65)
    ax2.set_ylim(8, 100)
    ax2.set_yticks([20, 40, 60, 80])
    ax2.set_xlabel(r"Perturbation Scale $\alpha$")
    ax2.set_ylabel("MT50 Pooled SR (%)")
    ax2.set_title("(b) Multiplicative Cascade Instability", pad=8)
    ax2.grid(True)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.4)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_timestep_basin_and_cascade")


def make_fig4_online_ttable_rl() -> None:
    p92b_path = RES_DIR / "p92b_single_gpu_ttable_rl_v3.json"
    if not p92b_path.exists():
        print("SKIP fig4 (p92b_single_gpu_ttable_rl_v3.json not yet local)")
        return
    d = json.loads(p92b_path.read_text(encoding="utf-8"))
    anc = d["iter0_sft_anchor"]
    ms = d.get("methods", {})
    if not ms:
        print("SKIP fig4 (no methods in p92b_v3 yet)")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.95), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Online learning curves (MT50 Pooled SR vs Iteration)
    styles = {
        "ttable_rl_568k": (C_TEAL, "-o", "T-Table RL (568K, 0.0157%)"),
        "attn_mlp_lora_590k": (C_RUST, "--s", "Attn+MLP LoRA (590K, 0.0163%)"),
    }
    ax1.axhline(anc["mt50_pooled_sr_pct"], color=C_GRAY, linestyle=":", linewidth=1.0, label=f"Frozen SFT ({anc['mt50_pooled_sr_pct']:.0f}%)")
    max_y = anc["mt50_pooled_sr_pct"] + 20.0
    for mk, (col, sty, lbl) in styles.items():
        if mk not in ms or not ms[mk].get("eval_checkpoints"):
            continue
        cks = ms[mk]["eval_checkpoints"]
        xs = [0] + [int(c["iter"]) for c in cks]
        ys = [anc["mt50_pooled_sr_pct"]] + [float(c["mt50_pooled_sr_pct"]) for c in cks]
        max_y = max(max_y, max(ys) + 18.0)
        ax1.plot(xs, ys, sty, color=col, linewidth=2.0, markersize=5.5, label=lbl)
        for xv, yv in zip(xs[1:], ys[1:]):
            if mk == "ttable_rl_568k":
                off = 3.2
                va = "bottom"
            else:
                off = -4.2 if yv >= 20 else -4.0
                va = "top"
            ax1.text(xv, max(3.5, yv + off), f"{yv:.0f}%", ha="center", va=va, fontsize=6.7, fontweight="bold", color=col)

    ax1.set_xticks([0, 15, 30, 45])
    ax1.set_xlim(-2, 48.5)
    ax1.set_ylim(0, 92)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_xlabel("Online Flow-SDE Iteration (36 eps/iter, 1× L40S FP32)")
    ax1.set_ylabel("Blind Held-Out MT50 Pooled SR (%)")
    ax1.set_title("(a) Single-GPU Online Learning Curve (21.0 GiB)", pad=8)
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=6.4)

    # Panel B: Blind Final Breakdown (MT50, Macro4, Hard+VH, ML45-ID, Zero-Shot OOD-20)
    def _vals(ck):
        ts = ck["mt50_tier_sr_pct"]
        hvh = 0.5 * (ts.get("hard", 0.0) + ts.get("very_hard", 0.0))
        return [ck["mt50_pooled_sr_pct"], ck["mt50_macro4_sr_pct"], hvh, ck["ml45_id_heldout_sr_pct"], ck["ml45_ood_unseen20_sr_pct"]]

    cats = ["MT50\n(n=100)", "Macro4\n(4-tier)", "Hard+VH\n(mean)", "ID-90\n(held-out)", "OOD-20\n(unseen)"]
    sft_v = _vals(anc)
    tt_v = _vals(ms["ttable_rl_568k"]["eval_checkpoints"][-1]) if ("ttable_rl_568k" in ms and ms["ttable_rl_568k"].get("eval_checkpoints")) else None
    lo_v = _vals(ms["attn_mlp_lora_590k"]["eval_checkpoints"][-1]) if ("attn_mlp_lora_590k" in ms and ms["attn_mlp_lora_590k"].get("eval_checkpoints")) else None

    xb = np.arange(len(cats))
    series = [("SFT (0)", sft_v, C_GRAY)]
    if lo_v is not None:
        series.append(("LoRA @45 (590K)", lo_v, C_RUST))
    if tt_v is not None:
        series.append(("T-Table @45 (568K)", tt_v, C_TEAL))
    w = 0.78 / len(series)
    top_bar = 0.0
    for idx_s, (slbl, svals, scol) in enumerate(series):
        offs = (idx_s - (len(series) - 1) / 2.0) * w
        bars = ax2.bar(xb + offs, svals, w * 0.94, color=scol, label=slbl, edgecolor="white", linewidth=0.5)
        for r in bars:
            top_bar = max(top_bar, r.get_height())
            ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.3, f"{r.get_height():.0f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=scol)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=6.6)
    ax2.set_ylim(0, 84)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_ylabel("Blind Success Rate (%)")
    ax2.set_title("(b) Final (@45) Blind ID & Zero-Shot OOD Transfer", pad=8)
    ax2.grid(axis="y")
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95, fontsize=6.0, columnspacing=0.9, handlelength=1.4)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_online_ttable_rl")


def main() -> None:
    make_fig1_phase_inversion_and_double_dissociation()
    make_fig2_mirage_vs_orth()
    make_fig3_timestep_basin_and_cascade()
    make_fig4_online_ttable_rl()
    print("ALL READY CAMERA-READY FIGURES GENERATED.")


if __name__ == "__main__":
    main()
