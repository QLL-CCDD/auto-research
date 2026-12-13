#!/usr/bin/env python3
"""
Single-Source-of-Truth Analyzer & Plotter for C-A2 (Pre-Contact Idle AoI Law).
Reads ONLY real JSON artifacts under experiments/ca02_precontact_aoi/results/:
  1) ca02_0gpu_libero_latency_audit.json  -> Table 1 + Fig 1 (10Hz vs 20Hz latency slack)
  2) p101_ca02_aoi_libero_pi05.json       -> Table 2 + Fig 2 (6-arm Pareto & AoI@contact, when present)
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
    p = RES_DIR / "ca02_0gpu_libero_latency_audit.json"
    if not p.exists():
        print(f"[SKIP] Missing {p}")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d["suite_breakdown"]

    lines = [
        "# Table 1 (C-A2): 0-GPU LIBERO Free-Space Call Slack & Frequency-Latency Degradation (3.3B Pi0.5 FP32)",
        "",
        "| Suite | Freq | Episodes | Vanilla SR (%) | Mean Steps | Mean Calls | Mean Delay (ticks) | Est. Gripper Flips | Calls / Gripper Flip |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['suite']}` | {r['freq']} | {r['n_episodes']} | {r['vanilla_sr_pct']:.2f} | "
            f"{r['mean_steps']:.1f} | {r['mean_infer_calls']:.2f} | {r['mean_real_delay_ticks']:.2f} | "
            f"{r['est_gripper_flips_per_ep']:.2f} | **{r['calls_per_gripper_flip']:.2f}x** |"
        )
    s10 = d["summary_by_freq"]["10hz"]
    s20 = d["summary_by_freq"]["20hz"]
    lines += [
        "",
        f"> **Pooled 4-Suite Summary**: 10Hz Vanilla SR = **{s10['mean_sr_pct']:.2f}%** ({s10['mean_infer_calls']:.2f} calls, **{s10['mean_calls_per_gripper_flip']:.2f} calls/flip**) -> 20Hz Vanilla SR = **{s20['mean_sr_pct']:.2f}%** ({s20['mean_infer_calls']:.2f} calls, **{s20['mean_calls_per_gripper_flip']:.2f} calls/flip**; drop = **{s20['mean_sr_pct'] - s10['mean_sr_pct']:+.2f} pp**).",
        "",
    ]
    out_md = TAB_DIR / "table1_0gpu_slack.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[WROTE] {out_md}")

    # Fig 1: Side-by-side 10Hz vs 20Hz SR drop and Calls-per-Gripper-Flip slack
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    labels = ["Spatial", "Object", "Goal", "Long (10)"]
    by_key = {(r["suite"], r["freq"]): r for r in rows}

    sr10 = [by_key[(s, "10hz")]["vanilla_sr_pct"] for s in suites]
    sr20 = [by_key[(s, "20hz")]["vanilla_sr_pct"] for s in suites]
    cpf10 = [by_key[(s, "10hz")]["calls_per_gripper_flip"] for s in suites]
    cpf20 = [by_key[(s, "20hz")]["calls_per_gripper_flip"] for s in suites]

    x = np.arange(len(suites))
    w = 0.35
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=220)

    b1 = ax1.bar(x - w / 2, sr10, w, label="10Hz (delay ~3 ticks)", color="#2b6cb0")
    b2 = ax1.bar(x + w / 2, sr20, w, label="20Hz (delay ~6 ticks)", color="#c53030")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Closed-Loop Success Rate (%)", fontsize=10)
    ax1.set_title("(a) Latency-Induced SR Collapse (3.3B Pi0.5 FP32)", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    ax1.legend(frameon=True, fontsize=8.5, loc="upper right")

    b3 = ax2.bar(x - w / 2, cpf10, w, label="10Hz Calls / Gripper Flip", color="#2f855a")
    b4 = ax2.bar(x + w / 2, cpf20, w, label="20Hz Calls / Gripper Flip", color="#dd6b20")
    for bars in (b3, b4):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.2, f"{h:.1f}x", ha="center", va="bottom", fontsize=8.5)
    ax2.axhline(1.0, color="#1a202c", linestyle=":", linewidth=1.2, label="1.0x Ideal Contact-Only Floor")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylim(0, max(cpf10 + cpf20) * 1.25)
    ax2.set_ylabel("GPU Inference Calls per Gripper Transition", fontsize=10)
    ax2.set_title("(b) Massive Free-Space Inference Call Slack", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.legend(frameon=True, fontsize=8.5, loc="upper left")

    fig.suptitle("C-A2 Empirical Motivation: Why Eager Periodic Polling Wastes Calls Yet Suffers High Contact AoI", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_png = FIG_DIR / "fig1_libero_latency_slack.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[WROTE] {out_png}")


def build_gpu_outputs() -> None:
    p = RES_DIR / "p101_ca02_aoi_libero_pi05.json"
    if not p.exists():
        print(f"[PENDING GPU] {p.name} not yet present locally.")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    sm = d.get("summary", {})
    gate = d.get("gate_a", {})
    order = ["eager_async", "periodic_h10", "periodic_h18", "naive_pixeldiff", "gripper_only_lookahead", "precontact_idle_aoi"]
    arms = [a for a in order if a in sm]

    lines = [
        "# Table 2 (C-A2): Paired Burst-Latency 6-Arm Showdown on LIBERO (3.3B Pi0.5 FP32)",
        "",
        "| Arm | N | SR (%) | Mean Calls | Call Cut vs Eager | Mean AoI @ Flip (ticks) | Starvation Steps | Delta vs Eager (pp, W/L, p) | Delta vs Periodic-H18 (pp, W/L, p) |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for a in arms:
        r = sm[a]
        ve = r["vs_eager_async"]
        vp = r["vs_periodic_h18"]
        lines.append(
            f"| `{a}` | {r['n']} | **{r['sr_pct']:.2f}** | {r['mean_infer_calls']:.2f} | {r['call_reduction_vs_eager_x']:.2f}x | "
            f"{r['mean_aoi_at_gripper_flip_ticks']:.2f} | {r['total_starvation_steps']} | "
            f"{ve['delta_pp']:+.2f} ({ve['wins']}/{ve['losses']}, p={ve['mcnemar_p']:.4f}) | "
            f"{vp['delta_pp']:+.2f} ({vp['wins']}/{vp['losses']}, p={vp['mcnemar_p']:.4f}) |"
        )
    lines += [
        "",
        f"> **Gate A Verdict**: `{gate.get('verdict', 'UNKNOWN')}` | Ours SR = `{gate.get('ours_sr_pct')}%` | vs Eager = `{gate.get('delta_vs_eager_pp'):+.2f} pp` | vs Periodic-H18 = `{gate.get('delta_vs_periodic_h18_pp'):+.2f} pp` | Call Cut = `{gate.get('call_reduction_vs_eager_x'):.2f}x`.",
        "",
    ]
    out_md = TAB_DIR / "table2_gpu_burst_showdown.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[WROTE] {out_md}")

    # Fig 2: Compute-Accuracy Pareto + AoI at Contact
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=220)
    colors = {
        "eager_async": "#c53030",
        "periodic_h10": "#718096",
        "periodic_h18": "#4a5568",
        "naive_pixeldiff": "#dd6b20",
        "gripper_only_lookahead": "#3182ce",
        "precontact_idle_aoi": "#2f855a",
    }
    for a in arms:
        r = sm[a]
        mk = "*" if a == "precontact_idle_aoi" else "o"
        sz = 200 if a == "precontact_idle_aoi" else 90
        ax1.scatter(r["mean_infer_calls"], r["sr_pct"], s=sz, marker=mk, color=colors.get(a, "#2b6cb0"), label=a, zorder=5)
        ax1.annotate(a.replace("_", "\n"), (r["mean_infer_calls"], r["sr_pct"]), textcoords="offset points", xytext=(6, 4), fontsize=7.8)
    ax1.set_xlabel("Mean GPU Inference Calls per Episode (lower = cheaper)", fontsize=9.8)
    ax1.set_ylabel("Closed-Loop Success Rate (%)", fontsize=9.8)
    ax1.set_title("(a) Compute-Success Pareto under Heavy-Tail Burst Latency", fontsize=10.2, fontweight="bold")
    ax1.grid(True, alpha=0.3, linestyle="--")

    aois = [sm[a]["mean_aoi_at_gripper_flip_ticks"] for a in arms]
    bars = ax2.barh(arms, aois, color=[colors.get(a, "#2b6cb0") for a in arms])
    for b in bars:
        w_val = b.get_width()
        ax2.text(w_val + 0.12, b.get_y() + b.get_height() / 2, f"{w_val:.2f}", va="center", fontsize=8.5)
    ax2.set_xlabel("Mean Age-of-Information at Gripper Flip (ticks, lower = fresher)", fontsize=9.5)
    ax2.set_title("(b) Pre-Contact Freshness Mechanism Verification", fontsize=10.2, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3, linestyle="--")

    fig.tight_layout()
    out_png = FIG_DIR / "fig2_ca02_pareto_and_aoi.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[WROTE] {out_png}")


if __name__ == "__main__":
    build_0gpu_outputs()
    build_gpu_outputs()
