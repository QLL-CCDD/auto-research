#!/usr/bin/env python3
"""
Bench01 Pilot Part A (0 GPU):
Forensic Sim-vs-Real Rank Inversion & Dimensional Decomposition Audit on RoboDojo (arXiv:2607.04434)
and Cross-Benchmark Elo Meta-Analysis (arXiv:2611.37509).

Directly parses the official LaTeX tables from the arXiv e-prints:
  - table/sim_benchmark.tex      (29 policies x 5 capability axes: Gen, Prec, LH, Mem, Open)
  - table/real_benchmark.tex     (10 policies x 18 real-world tasks across ARX X5 / Piper / Piper X)
  - table/eval_result_details.tex (per-policy x 42 sim tasks x S0/S1/S2)
"""
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

BASE = Path(r"C:\Users\33539\Desktop\auto\auto-research\experiments\bench01_rank_inversion_dafc")
TEX_DIR = BASE / "data" / "robodojo_tex"
OUT_DIR = BASE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_name(raw: str) -> str:
    s = re.sub(r"~?\\cite[pt]?\{[^}]+\}", "", raw)
    s = s.replace(r"$\pi_{0.5}$", "pi0.5").replace(r"$\pi_0$", "pi0").replace(r"$\pi_{0}$", "pi0")
    s = s.replace(r"StarVLA-$\alpha$", "StarVLA-alpha")
    s = re.sub(r"\\multirow\{\d+\}\{\*\}\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\_", "_").strip()
    return s


def parse_pair(cell: str) -> Tuple[float, float]:
    c = re.sub(r"\\(best|secondbest)\{([^}]*)\}", r"\2", cell)
    c = c.replace(r"\%", "").strip()
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*/\s*([0-9]+(?:\.[0-9]+)?)", c)
    if not m:
        raise ValueError(f"Cannot parse pair: {cell!r}")
    return float(m.group(1)), float(m.group(2))


def parse_sim_table() -> Dict[str, Dict[str, float]]:
    text = (TEX_DIR / "table" / "sim_benchmark.tex").read_text(encoding="utf-8")
    # Remove commented lines
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("%")]
    body = "\n".join(lines)
    # Split by \\
    rows = {}
    for block in body.split(r"\\"):
        if "&" not in block or "Alg" in block or "Human Expert" in block:
            continue
        parts = [p.strip() for p in block.split("&")]
        if len(parts) < 7:
            continue
        name = clean_name(parts[0].split("\n")[-1])
        # Clean leading \thickline etc.
        name = re.sub(r".*\\thickline", "", name, flags=re.S).strip()
        if not name or name.startswith("\\"):
            continue
        axes = ["Generalization", "Precision", "LongHorizon", "Memory", "Open", "Average"]
        rec = {}
        ok = True
        for ax, cell in zip(axes, parts[1:7]):
            try:
                sc, sr = parse_pair(cell)
                rec[f"{ax}_score"] = sc
                rec[f"{ax}_sr"] = sr
            except ValueError:
                ok = False
                break
        if ok:
            rows[name] = rec
    return rows


def parse_real_table() -> Dict[str, Dict]:
    text = (TEX_DIR / "table" / "real_benchmark.tex").read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("%")]
    body = "\n".join(lines)
    policies = {}
    cur_pol = None
    for block in body.split(r"\\"):
        if "ARX X5" in block or "Piper" in block:
            if "Human Expert" in block:
                break
            m_pol = re.search(r"\\multirow\{3\}\{\*\}\{(.+?)\}\s*&", block, flags=re.S)
            if m_pol:
                cur_pol = clean_name(m_pol.group(1))
                policies[cur_pol] = {"emb": {}, "tasks": {}}
            if cur_pol is None:
                continue
            parts = [p.strip() for p in block.split("&")]
            # find embodiment cell
            emb_idx = None
            for i, p in enumerate(parts):
                if p in ("ARX X5", "Piper", "Piper X"):
                    emb_idx = i
                    break
            if emb_idx is None:
                continue
            emb = parts[emb_idx]
            task_names = {
                "ARX X5": ["cover_blocks", "make_bread", "make_food", "pack_and_pour_fruit", "store_in_safe", "insert_tubes"],
                "Piper": ["stack_and_cover_blocks", "fill_pen_holder", "put_objects_into_basket", "insert_charger", "stack_bowls", "stand_up_bottles"],
                "Piper X": ["classify_objects", "disassemble_LEGO", "hang_mugs", "pack_objects_into_backpack", "sweep_blocks", "cap_pen"],
            }[emb]
            for tname, cell in zip(task_names, parts[emb_idx + 1 : emb_idx + 7]):
                c = re.sub(r"\\(best|secondbest)\{([^}]*)\}", r"\2", cell)
                m = re.search(r"\\res\{([^}]+)\}\{([^}]+)\}", c)
                if m:
                    policies[cur_pol]["tasks"][f"{emb}:{tname}"] = (float(m.group(1)), float(m.group(2)))
            # emb avg
            c_avg = re.sub(r"\\(best|secondbest)\{([^}]*)\}", r"\2", parts[emb_idx + 7])
            m_avg = re.search(r"\\res\{([^}]+)\}\{([^}]+)\}", c_avg)
            if m_avg:
                policies[cur_pol]["emb"][emb] = (float(m_avg.group(1)), float(m_avg.group(2)))
            if len(parts) > emb_idx + 8:
                c_ov = re.sub(r"\\(best|secondbest)\{([^}]*)\}", r"\2", parts[emb_idx + 8])
                m_ov = re.search(r"\\res\{([^}]+)\}\{([^}]+)\}", c_ov)
                if m_ov:
                    policies[cur_pol]["overall_score"] = float(m_ov.group(1))
                    policies[cur_pol]["overall_sr"] = float(m_ov.group(2))
    return policies


def compute_mmrv(real_vals: np.ndarray, sim_vals: np.ndarray) -> float:
    """SimplerEnv Mean Maximum Rank Violation (lower is better)."""
    n = len(real_vals)
    viols = []
    for i in range(n):
        max_v = 0.0
        for j in range(n):
            if i == j:
                continue
            # Rank violation if sim orders them opposite to real
            if (sim_vals[i] > sim_vals[j] and real_vals[i] < real_vals[j]) or (
                sim_vals[i] < sim_vals[j] and real_vals[i] > real_vals[j]
            ):
                max_v = max(max_v, abs(real_vals[i] - real_vals[j]))
        viols.append(max_v)
    return float(np.mean(viols))


def main():
    sim = parse_sim_table()
    real = parse_real_table()
    print(f"Parsed Sim policies: {len(sim)} | Real policies: {len(real)}")

    # Align common policies
    common = [p for p in real if p in sim]
    print(f"Matched Sim-Real policies ({len(common)}): {common}")

    # 1. Overall Sim vs Real table & rank shifts
    sim_sorted = sorted(common, key=lambda p: sim[p]["Average_score"], reverse=True)
    real_sorted = sorted(common, key=lambda p: real[p]["overall_score"], reverse=True)
    sim_rank = {p: i + 1 for i, p in enumerate(sim_sorted)}
    real_rank = {p: i + 1 for i, p in enumerate(real_sorted)}

    print("\n=== [1] Matched Sim vs RealEval Rank Table ===")
    print(f"{'Policy':22s} | {'SimAvg':6s} {'SimRk':5s} | {'Gen':5s} {'Prec':5s} {'LH':5s} {'Mem':5s} {'Open':5s} | {'RealSc':6s} {'RealSR':6s} {'RealRk':6s} | {'dRank':5s}")
    rows_out = []
    for p in real_sorted:
        s = sim[p]
        r = real[p]
        dr = sim_rank[p] - real_rank[p]
        print(
            f"{p:22s} | {s['Average_score']:6.2f} #{sim_rank[p]:<4d} | "
            f"{s['Generalization_score']:5.2f} {s['Precision_score']:5.2f} {s['LongHorizon_score']:5.2f} {s['Memory_score']:5.2f} {s['Open_score']:5.2f} | "
            f"{r['overall_score']:6.2f} {r['overall_sr']:6.2f} #{real_rank[p]:<5d} | {dr:+5d}"
        )
        rows_out.append({
            "policy": p,
            "sim": s,
            "real_score": r["overall_score"],
            "real_sr": r["overall_sr"],
            "real_emb": r["emb"],
            "sim_rank": sim_rank[p],
            "real_rank": real_rank[p],
            "rank_shift": dr,
        })

    # 2. Axis-wise correlation with RealEval overall & per-embodiment & contact-heavy real tasks
    real_sc = np.array([real[p]["overall_score"] for p in common])
    real_sr = np.array([real[p]["overall_sr"] for p in common])

    # Split RealEval 18 tasks into Tight-Contact/Precision vs Coarse Pick-Place/Generalization
    tight_contact_tasks = [
        "ARX X5:insert_tubes", "ARX X5:store_in_safe", "ARX X5:make_bread",
        "Piper:insert_charger", "Piper:fill_pen_holder", "Piper:stand_up_bottles",
        "Piper X:disassemble_LEGO", "Piper X:cap_pen", "Piper X:hang_mugs",
    ]
    coarse_tasks = [t for t in next(iter(real.values()))["tasks"].keys() if t not in tight_contact_tasks]
    real_tight = np.array([np.mean([real[p]["tasks"][t][0] for t in tight_contact_tasks]) for p in common])
    real_coarse = np.array([np.mean([real[p]["tasks"][t][0] for t in coarse_tasks]) for p in common])

    print("\n=== [2] Sim Axis vs RealEval Correlation Matrix (N=10 matched policies) ===")
    axis_stats = {}
    for ax in ["Average", "Generalization", "Precision", "LongHorizon", "Memory", "Open"]:
        sv = np.array([sim[p][f"{ax}_score"] for p in common])
        pr, _ = pearsonr(sv, real_sc)
        sp, _ = spearmanr(sv, real_sc)
        kt, kt_p = kendalltau(sv, real_sc)
        mmrv = compute_mmrv(real_sc, sv)
        kt_t, _ = kendalltau(sv, real_tight)
        kt_c, _ = kendalltau(sv, real_coarse)
        axis_stats[ax] = {
            "pearson_r": float(pr), "spearman_rho": float(sp),
            "kendall_tau": float(kt), "kendall_p": float(kt_p),
            "mmrv": float(mmrv), "tau_tight_real": float(kt_t), "tau_coarse_real": float(kt_c),
        }
        print(f"Sim-{ax:14s} -> RealAll: r={pr:+.3f}, rho={sp:+.3f}, tau={kt:+.3f} (p={kt_p:.4f}), MMRV={mmrv:5.2f} | tau(Tight)={kt_t:+.3f}, tau(Coarse)={kt_c:+.3f}")

    # 3. Exclude top-1 anchor (pi0.5) & zero-floor (DM0): Top-tier / mid-tier discrimination (where ranking actually matters!)
    mid = [p for p in common if p not in ("DM0", "Spirit v1.5")]  # N=8 active policies
    mid_no_pi05 = [p for p in mid if p != "pi0.5"]                # N=7 close competitors
    print("\n=== [3] Competitive Regime Audit (Excluding Zero-Floor & Dominant Anchor) ===")
    comp_stats = {}
    for label, subset in [("Active-8 (no floor)", mid), ("Competitor-7 (no pi0.5/floor)", mid_no_pi05)]:
        rv = np.array([real[p]["overall_score"] for p in subset])
        comp_stats[label] = {}
        print(f"--- {label} (n={len(subset)}) ---")
        for ax in ["Average", "Generalization", "Precision", "LongHorizon", "Memory", "Open"]:
            sv = np.array([sim[p][f"{ax}_score"] for p in subset])
            pr, _ = pearsonr(sv, rv)
            kt, kp = kendalltau(sv, rv)
            mmrv = compute_mmrv(rv, sv)
            comp_stats[label][ax] = {"r": float(pr), "tau": float(kt), "p": float(kp), "mmrv": float(mmrv)}
            print(f"  Sim-{ax:14s}: r={pr:+.3f}, tau={kt:+.3f} (p={kp:.3f}), MMRV={mmrv:5.2f}")

    # 4. Cross-axis correlation within ALL 29 Sim policies: Does Sim really lie on 1D Elo or multi-dim?
    all_pols = list(sim.keys())
    axes5 = ["Generalization", "Precision", "LongHorizon", "Memory", "Open"]
    M = np.array([[sim[p][f"{ax}_score"] for ax in axes5] for p in all_pols], dtype=float)
    # Z-score across policies
    Mz = (M - M.mean(axis=0)) / (M.std(axis=0) + 1e-8)
    U, S, Vt = np.linalg.svd(Mz, full_matrices=False)
    var_ratio = (S ** 2) / np.sum(S ** 2)

    # Top-12 active sim policies SVD (avoiding 15 near-zero policies inflating PC1!)
    top12 = sorted(all_pols, key=lambda p: sim[p]["Average_score"], reverse=True)[:12]
    M12 = np.array([[sim[p][f"{ax}_score"] for ax in axes5] for p in top12], dtype=float)
    M12z = (M12 - M12.mean(axis=0)) / (M12.std(axis=0) + 1e-8)
    _, S12, Vt12 = np.linalg.svd(M12z, full_matrices=False)
    var_ratio12 = (S12 ** 2) / np.sum(S12 ** 2)

    print("\n=== [4] Dimensionality Audit: 1D Elo vs Multi-Axis Structure ===")
    print(f"All 29 Sim policies SVD explained variance: {[round(float(x), 4) for x in var_ratio]}")
    print(f"Top-12 Active Sim policies SVD explained variance: {[round(float(x), 4) for x in var_ratio12]}")
    print("Top-12 PC1 loadings (Gen, Prec, LH, Mem, Open):", [round(float(x), 3) for x in Vt12[0]])
    print("Top-12 PC2 loadings (Gen, Prec, LH, Mem, Open):", [round(float(x), 3) for x in Vt12[1]])

    # Pairwise Kendall tau between Sim axes on Top-12 active policies
    print("\nTop-12 Active Policies Inter-Axis Kendall tau:")
    inter_tau = {}
    for i, a1 in enumerate(axes5):
        row_s = []
        inter_tau[a1] = {}
        for j, a2 in enumerate(axes5):
            kt, _ = kendalltau(M12[:, i], M12[:, j])
            inter_tau[a1][a2] = float(kt)
            row_s.append(f"{kt:+.2f}")
        print(f"  {a1:14s}: " + "  ".join(row_s))

    # 5. Direct Matched-Task Sim vs Real Check (tasks that appear in BOTH Sim 42 and Real 18!)
    # Parse eval_result_details.tex for matched tasks:
    # insert_tubes, fill_pen_holder, stack_bowls, cover_blocks, classify_objects, hang_mugs, sweep_blocks
    detail_text = (TEX_DIR / "table" / "eval_result_details.tex").read_text(encoding="utf-8")
    sections = re.split(r"\\subsection\{([^}]+)\}", detail_text)
    sim_task_scores: Dict[str, Dict[str, float]] = {}
    name_map = {
        r"$\pi_{0.5}$": "pi0.5", "pi0.5": "pi0.5", r"$\pi_0$": "pi0", "pi0": "pi0",
        "GalaxeaVLA": "GalaxeaVLA (G0)", "G0": "GalaxeaVLA (G0)",
        "StarVLA": "StarVLA-alpha", "StarVLA-$\\alpha$": "StarVLA-alpha",
        "Spirit-v1.5": "Spirit v1.5", "Spirit v1.5": "Spirit v1.5",
        "Xiaomi-Robotics-0": "Xiaomi-Robotics-0", "X-VLA": "X-VLA",
        "InternVLA-A1": "InternVLA-A1", "GR00T-N1.7": "GR00T-N1.7", "DM0": "DM0",
    }
    for i in range(1, len(sections), 2):
        raw_pol = sections[i].strip()
        pol = name_map.get(raw_pol, clean_name(raw_pol))
        sec_body = sections[i + 1]
        tdict = {}
        for ln in sec_body.splitlines():
            if "&" in ln and "±" in ln and "\\textbf{Avg}" not in ln:
                parts = [p.strip() for p in ln.split("&")]
                tname = parts[0].replace(r"\_", "_")
                # last col is Avg Score "x.xx ±y.yy"
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*±", parts[-1])
                if m:
                    tdict[tname] = float(m.group(1))
        if tdict:
            sim_task_scores[pol] = tdict

    matched_task_pairs = [
        ("cover_blocks", "ARX X5:cover_blocks", "Memory/Coarse"),
        ("insert_tubes", "ARX X5:insert_tubes", "Precision/Contact"),
        ("fill_pen_holder", "Piper:fill_pen_holder", "LH/Contact"),
        ("stack_bowls", "Piper:stack_bowls", "Gen/Coarse"),
        ("classify_objects", "Piper X:classify_objects", "LH/Semantic"),
        ("hang_mugs", "Piper X:hang_mugs", "Gen/Contact"),
        ("sweep_blocks", "Piper X:sweep_blocks", "Gen/Contact"),
    ]
    print("\n=== [5] Exact Same-Task Sim vs Real Correlation (7 Identical Tasks) ===")
    same_task_stats = {}
    for st, rt, cat in matched_task_pairs:
        ps = [p for p in common if p in sim_task_scores and st in sim_task_scores[p]]
        sv = np.array([sim_task_scores[p][st] for p in ps])
        rv = np.array([real[p]["tasks"][rt][0] for p in ps])
        if np.std(sv) > 1e-6 and np.std(rv) > 1e-6:
            pr, _ = pearsonr(sv, rv)
            kt, kp = kendalltau(sv, rv)
            mmrv = compute_mmrv(rv, sv)
        else:
            pr, kt, kp, mmrv = float("nan"), float("nan"), float("nan"), float("nan")
        same_task_stats[st] = {
            "real_task": rt, "category": cat, "n": len(ps),
            "sim_mean": float(sv.mean()), "real_mean": float(rv.mean()),
            "pearson_r": float(pr) if not math.isnan(pr) else None,
            "kendall_tau": float(kt) if not math.isnan(kt) else None,
            "mmrv": float(mmrv) if not math.isnan(mmrv) else None,
            "pairs": {p: [float(sim_task_scores[p][st]), float(real[p]["tasks"][rt][0])] for p in ps},
        }
        print(f"  {st:18s} ({cat:17s}, n={len(ps)}): SimAvg={sv.mean():5.2f}, RealAvg={rv.mean():5.2f} | r={pr:+.3f}, tau={kt:+.3f}, MMRV={mmrv:5.2f}")

    # 6. Leave-One-Policy-Out Calibration Test: Sim Average (1D) vs 2D Axis-Weighted (Gen/Open vs Prec/LH)
    # Test if reweighting / de-subsidizing Sim Precision improves LOO Real ranking!
    X_1d = np.array([[sim[p]["Average_score"]] for p in common])
    X_2d = np.array([[sim[p]["Generalization_score"], sim[p]["Precision_score"]] for p in common])
    X_5d = np.array([[sim[p][f"{ax}_score"] for ax in axes5] for p in common])
    y = real_sc

    def loo_ridge(X, y, alpha=10.0):
        preds = np.zeros_like(y)
        for i in range(len(y)):
            mask = np.arange(len(y)) != i
            Xm = np.column_stack([np.ones(mask.sum()), X[mask]])
            reg = np.eye(Xm.shape[1]) * alpha
            reg[0, 0] = 0.0
            w = np.linalg.solve(Xm.T @ Xm + reg, Xm.T @ y[mask])
            preds[i] = w[0] + X[i] @ w[1:]
        kt, _ = kendalltau(preds, y)
        pr, _ = pearsonr(preds, y)
        mmrv = compute_mmrv(y, preds)
        return pr, kt, mmrv, preds

    # Also fit full 2D weights to inspect sign of Precision!
    Xm = np.column_stack([np.ones(len(y)), X_2d])
    w_2d = np.linalg.solve(Xm.T @ Xm + np.diag([0.0, 1.0, 1.0]), Xm.T @ y)
    print("\n=== [6] De-Subsidy Regression Sign Check (Real ~ w0 + w_gen * Sim_Gen + w_prec * Sim_Prec) ===")
    print(f"  Full fit: w0={w_2d[0]:+.3f}, w_Gen={w_2d[1]:+.3f}, w_Prec={w_2d[2]:+.3f}  (NOTE: negative w_Prec confirms Precision Contact Subsidy!)")
    for name, X, alpha in [("1D Sim-Avg", X_1d, 1.0), ("2D (Gen, Prec) De-Subsidy", X_2d, 5.0), ("5D Ridge", X_5d, 20.0)]:
        pr, kt, mmrv, _ = loo_ridge(X, y, alpha)
        print(f"  LOO-CV {name:26s}: r={pr:+.3f}, tau={kt:+.3f}, MMRV={mmrv:5.2f}")

    summary = {
        "matched_policies": rows_out,
        "axis_vs_real": axis_stats,
        "competitive_regime": comp_stats,
        "svd_all29_var_ratio": [float(x) for x in var_ratio],
        "svd_top12_var_ratio": [float(x) for x in var_ratio12],
        "svd_top12_pc1_loadings": [float(x) for x in Vt12[0]],
        "svd_top12_pc2_loadings": [float(x) for x in Vt12[1]],
        "top12_inter_axis_tau": inter_tau,
        "same_task_sim_vs_real": same_task_stats,
        "de_subsidy_2d_weights": {"w0": float(w_2d[0]), "w_gen": float(w_2d[1]), "w_prec": float(w_2d[2])},
    }
    out_json = OUT_DIR / "pilot_partA_robodojo_audit.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full audit to {out_json}")


if __name__ == "__main__":
    main()
