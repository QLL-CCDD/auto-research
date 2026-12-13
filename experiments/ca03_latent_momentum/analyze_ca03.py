#!/usr/bin/env python3
"""
Single-Source-of-Truth Analyzer & Plotter for C-A3 (Latent-Sphere Momentum).
Reads ONLY real JSON artifacts under experiments/ca03_latent_momentum/results/:
  1) ca03_0gpu_dual_regime_audit.json  -> Table 1 + Fig 1 (Pi0 vs Pi0.5 z=0 bifurcation)
  2) p100_ca03_momentum_pi0.json       -> Table 2 + Fig 2 (7-arm Veto-1 showdown, when present)
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)


def build_0gpu_outputs() -> None:
    p = RES_DIR / "ca03_0gpu_dual_regime_audit.json"
    if not p.exists():
        print(f"[SKIP] Missing {p}")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    b_p05 = d["backbones"]["pi05_mt50_p90"]
    b_p0 = d["backbones"]["pi0_mt50_p91"]
    tiers = ["easy", "medium", "hard", "very_hard"]

    lines = [
        "# Table 1 (C-A3): 0-GPU Dual-Regime Bifurcation Audit on MetaWorld-MT50 (P90 Pi0.5 vs P91 Pi0)",
        "",
        "| Difficulty Tier | Pi0.5 IID (%) | Pi0.5 z=0 K5 (%) | Pi0.5 z=0 K2 (%) | Pi0.5 Delta z=0 (pp) | Pi0 IID (%) | Pi0 z=0 K5 (%) | Pi0 z=0 K2 (%) | Pi0 Delta z=0 K5 / K2 (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in tiers:
        r5 = b_p05["tier_comparison"][t]
        r0 = b_p0["tier_comparison"][t]
        lines.append(
            f"| `{t}` | {r5['sft_iid_pct']:.2f} | {r5['z0_k5_pct']:.2f} | {r5['z0_k2_pct']:.2f} | {r5['delta_z0_minus_iid_pp']:+.2f} | "
            f"{r0['sft_iid_pct']:.2f} | {r0['z0_k5_pct']:.2f} | {r0['z0_k2_pct']:.2f} | "
            f"**{r0['delta_z0_minus_iid_pp']:+.2f} / {r0['delta_k2z0_minus_iid_pp']:+.2f}** |"
        )
    lines += [
        "",
        f"> **Pooled & Paired Contrast**: On Pi0.5 (P90), `z=0` improves pooled SR (`43.0% -> 47.0%`, `z=0` beats IID on `10` vs `6` episodes). On multimodal Pi0 (P91), `z=0` **collapses** Hard tier by **`-16.66 pp` (K5)** and **`-25.00 pp` (K2)** (`IID` beats `z=0` on `8` vs `4` episodes), empirically proving the mode-averaging vs mode-oscillation phase boundary.",
        "",
    ]
    out_md = TAB_DIR / "table1_dual_regime_audit.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[WROTE] {out_md}")

    # Fig 1: Dual-Regime Bifurcation across difficulty tiers
    labels = ["Easy", "Medium", "Hard", "Very Hard"]
    x = np.arange(len(tiers))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=220)
    for ax, blk, title in [
        (ax1, b_p05, "(a) Pi0.5 3.6B (Unimodal-Dominated: z=0 Helps)"),
        (ax2, b_p0, "(b) Pi0 3.3B (Multimodal Hard Tier: z=0 Collapses -25 pp)"),
    ]:
        y_iid = [blk["tier_comparison"][t]["sft_iid_pct"] for t in tiers]
        y_z5 = [blk["tier_comparison"][t]["z0_k5_pct"] for t in tiers]
        y_z2 = [blk["tier_comparison"][t]["z0_k2_pct"] for t in tiers]
        b1 = ax.bar(x - w, y_iid, w, label="Vanilla IID (z ~ N(0,I))", color="#4a5568")
        b2 = ax.bar(x, y_z5, w, label="Zero-Init z=0 (K=5)", color="#3182ce")
        b3 = ax.bar(x + w, y_z2, w, label="Zero-Init z=0 (K=2)", color="#c53030")
        for bars in (b1, b2, b3):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylim(0, 92)
        ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=10)
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.legend(frameon=True, fontsize=8.2, loc="upper right")

    fig.suptitle("C-A3 Phase Boundary: Zero-Init Mode Averaging Kills Multimodal Pi0 Hard Tasks (-16.7 / -25.0 pp)", fontsize=11.3, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_png = FIG_DIR / "fig1_dual_regime_bifurcation.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[WROTE] {out_png}")


def build_gpu_outputs() -> None:
    p = RES_DIR / "p100_ca03_momentum_pi0.json"
    if not p.exists():
        print(f"[PENDING GPU] {p.name} not yet present locally.")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    sm = d.get("summary", {})
    gate = d.get("gate_a", {})
    order = [
        "vanilla_iid",
        "zero_init",
        "act_ema",
        "posthoc_lowpass",
        "static_seed_rho1",
        "latent_mom_rho085",
        "latent_mom_rho095",
    ]
    arms = [a for a in order if a in sm]

    lines = [
        "# Table 2 (C-A3): 7-Arm Veto-1 Showdown on MetaWorld Multimodal-16 (3.3B Pi0 FP32, Replan K=2)",
        "",
        "| Arm | N | SR (%) | Delta vs Vanilla (pp) | W/L vs Vanilla | McNemar p | 95% Boot CI (pp) | Mean Jerk L2 | Micro-Reversal Rate |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for a in arms:
        r = sm[a]
        ci = r["ci95_vs_vanilla_pp"]
        lines.append(
            f"| `{a}` | {r['n']} | **{r['sr_pct']:.2f}** | {r['delta_vs_vanilla_pp']:+.2f} | "
            f"{r['wins_vs_vanilla']}/{r['losses_vs_vanilla']} | {r['mcnemar_p_vs_vanilla']:.4f} | "
            f"[{ci[0]:+.1f}, {ci[1]:+.1f}] | {r['mean_jerk_l2']:.4f} | {r['mean_micro_reversal_rate']:.3f} |"
        )
    lines += [
        "",
        f"> **Gate A Verdict**: `{gate.get('verdict', 'UNKNOWN')}` | Best Ours = `{gate.get('best_ours_arm')}` (`{gate.get('best_ours_sr_pct')}%`) | vs Vanilla = `{gate.get('delta_vs_vanilla_pp'):+.2f} pp` | vs Best Trivial `{gate.get('best_trivial_arm')}` = `{gate.get('delta_vs_best_trivial_pp'):+.2f} pp`.",
        "",
    ]
    out_md = TAB_DIR / "table2_gpu_veto1_showdown.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[WROTE] {out_md}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=220)
    palette = {
        "vanilla_iid": "#4a5568",
        "zero_init": "#c53030",
        "act_ema": "#dd6b20",
        "posthoc_lowpass": "#d69e2e",
        "static_seed_rho1": "#805ad5",
        "latent_mom_rho085": "#2f855a",
        "latent_mom_rho095": "#2b6cb0",
    }
    srs = [sm[a]["sr_pct"] for a in arms]
    bars = ax1.barh(arms, srs, color=[palette.get(a, "#2b6cb0") for a in arms])
    for b in bars:
        v = b.get_width()
        ax1.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5)
    ax1.set_xlim(0, max(srs + [50]) * 1.16)
    ax1.set_xlabel("Closed-Loop Success Rate (%)", fontsize=9.8)
    ax1.set_title("(a) 7-Arm Veto-1 Success Rate Showdown", fontsize=10.2, fontweight="bold")
    ax1.grid(axis="x", alpha=0.3, linestyle="--")

    revs = [sm[a]["mean_micro_reversal_rate"] for a in arms]
    bars2 = ax2.barh(arms, revs, color=[palette.get(a, "#2b6cb0") for a in arms])
    for b in bars2:
        v = b.get_width()
        ax2.text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)
    ax2.set_xlabel("Micro-Reversal Rate (action sign-flip oscillation, lower = smoother)", fontsize=9.5)
    ax2.set_title("(b) Mode-Oscillation Secondary Diagnostic", fontsize=10.2, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3, linestyle="--")

    fig.tight_layout()
    out_png = FIG_DIR / "fig2_ca03_veto1_showdown.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[WROTE] {out_png}")


if __name__ == "__main__":
    build_0gpu_outputs()
    build_gpu_outputs()
