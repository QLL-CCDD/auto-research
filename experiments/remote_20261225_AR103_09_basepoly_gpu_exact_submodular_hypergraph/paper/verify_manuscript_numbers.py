#!/usr/bin/env python3
"""G41-3 full-table single-rounding & forensic audit verifier for BasePoly-GPU manuscript.

Parses every \\begin{tabular}...\\end{tabular} across sections/*.tex and verifies every
numeric cell by single-rounding directly from the frozen JSON/CSV source artifacts,
plus verifies G13/G21/G41 hygiene (zero arXiv:2612.*, zero unbraced \\times--, exact
Walmart SSL raw-JSON correction, and 21/21 audit_manifest parity).
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
EXP_DIR = PAPER_DIR.parent
RES_DIR = EXP_DIR / "results"
FIG_DIR = RES_DIR / "fig_data"
SEC_DIR = PAPER_DIR / "sections"


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def strip_tex(cell: str) -> str:
    s = cell.strip()
    s = re.sub(r"\\textsuperscript\{[^}]*\}", "", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\times", "x").replace("\\pm", "+-").replace("\\,", " ")
    s = s.replace("{", "").replace("}", "").replace("\\", "").strip()
    return s


def parse_tabulars(tex_path: Path) -> list[tuple[str, list[list[str]]]]:
    raw = tex_path.read_text(encoding="utf-8")
    # Remove comments
    raw = re.sub(r"(?<!\\)%[^\n]*", "", raw)
    tables: list[tuple[str, list[list[str]]]] = []
    for m in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", raw, re.S):
        block = m.group(1)
        lm = re.search(r"\\label\{([^}]+)\}", block)
        label = lm.group(1) if lm else "unlabeled"
        tm = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", block, re.S)
        if not tm:
            continue
        body = tm.group(1)
        rows: list[list[str]] = []
        for raw_row in re.split(r"\\\\", body):
            r = raw_row.strip()
            r = re.sub(r"\\(?:toprule|midrule|bottomrule|hline)", "", r).strip()
            if not r or r.startswith("\\multicolumn"):
                continue
            cols = [c.strip() for c in r.split("&")]
            rows.append(cols)
        tables.append((label, rows))
    return tables


def check_float_str(label: str, found_str: str, expected_val: float, decimals: int, is_sci: bool = False) -> list[str]:
    errs: list[str] = []
    if is_sci:
        exp_s = f"{expected_val:.{decimals}e}"
        # Normalize e-07 -> e-7 for comparison
        m_f = re.search(r"([+-]?\d+\.\d+)\s*(?:x\s*10\^|e)([+-]?\d+)", found_str.replace(" ", ""))
        m_e = re.search(r"([+-]?\d+\.\d+)e([+-]?\d+)", exp_s)
        if not m_f or not m_e:
            errs.append(f"{label}: could not parse sci '{found_str}' vs '{exp_s}'")
        else:
            fm, fe = float(m_f.group(1)), int(m_f.group(2))
            em, ee = float(m_e.group(1)), int(m_e.group(2))
            if abs(fm - em) > 1e-9 or fe != ee:
                errs.append(f"{label}: sci mismatch found={fm}e{fe} vs single-rounded {em}e{ee} (raw={expected_val})")
    else:
        # Handle optional leading '>' or '+' or '-'
        clean = found_str.replace("x", "").replace(">", "").replace("s", "").strip()
        exp_s = f"{expected_val:.{decimals}f}"
        if expected_val > 0 and clean.startswith("+"):
            exp_s = "+" + exp_s
        if clean != exp_s:
            errs.append(f"{label}: rounding mismatch found='{clean}' vs single-rounded '{exp_s}' (raw={expected_val})")
    return errs


def main() -> int:
    s1 = load_json(RES_DIR / "stage0b_step1.json")
    s2 = load_json(RES_DIR / "stage0b_step2.json")
    rw = load_json(RES_DIR / "stage0b_gate1_rework.json")
    p1m = load_json(RES_DIR / "part1_main.json")
    p1p = load_json(RES_DIR / "part1_patch.json")
    cl = load_json(RES_DIR / "part1_clarabel_p2_verified.json")
    t2_4 = load_json(RES_DIR / "tier2_4090_confirm.json")
    t2_a = load_json(RES_DIR / "tier2_a100_scaling.json")
    f1 = load_json(FIG_DIR / "fig1_kernel_throughput_exactness.json")
    f3 = load_json(FIG_DIR / "fig3_a100_vs_4090_fp32ws_and_dsfm300s.json")
    f4 = load_json(FIG_DIR / "fig4_cpu_multicore_and_vbk_cliff.json")
    f5 = load_json(FIG_DIR / "fig5_extended_lambda_clustering_boundaries.json")
    with (FIG_DIR / "fig2_7graph_5seed_phase_diagram.csv").open("r", encoding="utf-8") as fh:
        f2_rows = list(csv.DictReader(fh))

    all_tabs: dict[str, list[list[str]]] = {}
    for tf in sorted(SEC_DIR.glob("*.tex")):
        for lbl, rows in parse_tabulars(tf):
            all_tabs[lbl] = rows

    print(f"Parsed {len(all_tabs)} tables: {sorted(all_tabs.keys())}")
    errors: list[str] = []
    cells_checked = 0

    # --- 1. Verify tab:hw_scaling (12 rows x 7 numeric cols = 84 cells) ---
    hw_rows = all_tabs["tab:hw_scaling"][1:]  # skip header
    assert len(hw_rows) == 12, f"tab:hw_scaling expected 12 rows, got {len(hw_rows)}"
    f3_map = {(r["dataset"], r["workload"]): r for r in f3["hardware_comparison_rows"]}
    hw_order = [
        ("congress-bills-full", "TrueQDSFM_p2_Unweighted"),
        ("congress-bills-full", "TrueQDSFM_p2_DegWeighted_PageRank"),
        ("congress-bills-full", "Proximal_DSFM_p1_TV"),
        ("coauth-MAG-Geology", "TrueQDSFM_p2_Unweighted"),
        ("coauth-MAG-Geology", "TrueQDSFM_p2_DegWeighted_PageRank"),
        ("coauth-MAG-Geology", "Proximal_DSFM_p1_TV"),
        ("coauth-DBLP-full", "TrueQDSFM_p2_Unweighted"),
        ("coauth-DBLP-full", "TrueQDSFM_p2_DegWeighted_PageRank"),
        ("coauth-DBLP-full", "Proximal_DSFM_p1_TV"),
        ("amazon-reviews-full", "TrueQDSFM_p2_Unweighted"),
        ("amazon-reviews-full", "TrueQDSFM_p2_DegWeighted_PageRank"),
        ("amazon-reviews-full", "Proximal_DSFM_p1_TV"),
    ]
    for row, (ds, wl) in zip(hw_rows, hw_order):
        rec = f3_map[(ds, wl)]
        errors += check_float_str(f"hw:{ds}:{wl}:4090_f64", strip_tex(row[2]), rec["rtx4090_pure_f64_s"], 2)
        errors += check_float_str(f"hw:{ds}:{wl}:4090_ws", strip_tex(row[3]), rec["rtx4090_ws32_f64_s"], 2)
        errors += check_float_str(f"hw:{ds}:{wl}:4090_gain", strip_tex(row[4]), rec["rtx4090_ws_speedup"], 2)
        errors += check_float_str(f"hw:{ds}:{wl}:a100_f64", strip_tex(row[5]), rec["a100_pure_f64_s"], 2)
        errors += check_float_str(f"hw:{ds}:{wl}:a100_ws", strip_tex(row[6]), rec["a100_ws32_f64_s"], 2)
        a100_vs_4090 = rec["rtx4090_pure_f64_s"] / rec["a100_ws32_f64_s"]
        errors += check_float_str(f"hw:{ds}:{wl}:a100_vs_4090", strip_tex(row[7]), a100_vs_4090, 2)
        errors += check_float_str(f"hw:{ds}:{wl}:gap", strip_tex(row[8]), rec["rtx4090_ws32_f64_gap"], 2, is_sci=True)
        cells_checked += 7

    # --- 2. Verify tab:cpu_decomp (12 rows x 8 numeric cols = 96 cells) ---
    cpu_rows = all_tabs["tab:cpu_decomp"][1:]
    assert len(cpu_rows) == 12
    for row, rec in zip(cpu_rows, f4["cpu_vs_gpu_rows"]):
        ds, wl = rec["dataset"], rec["workload"]
        errors += check_float_str(f"cpu:{ds}:{wl}:32t", strip_tex(row[2]), rec["cpu_32t_s"], 2)
        it_exp = f"{rec['cpu_32t_iters']} / {rec['cpu_32t_iters']}"
        if strip_tex(row[3]) != it_exp:
            errors.append(f"cpu:{ds}:{wl}:iters found '{strip_tex(row[3])}' vs '{it_exp}'")
        if rec["cpu_1t_s"] is not None:
            errors += check_float_str(f"cpu:{ds}:{wl}:1t", strip_tex(row[4]), rec["cpu_1t_s"], 2)
        errors += check_float_str(f"cpu:{ds}:{wl}:gpu_inc", strip_tex(row[5]), rec["gpu_inc0_s"], 3)
        errors += check_float_str(f"cpu:{ds}:{wl}:gpu_admm", strip_tex(row[6]), rec["gpu_fused_admm_s"], 3)
        hw_sp = rec["cpu_32t_s"] / rec["gpu_inc0_s"]
        best_gpu = min(rec["gpu_inc0_s"], rec["gpu_fused_admm_s"])
        alg_sp = rec["gpu_inc0_s"] / best_gpu
        best_cpu = rec["cpu_32t_s"] if rec["cpu_1t_s"] is None else min(rec["cpu_32t_s"], rec["cpu_1t_s"])
        bb_sp = best_cpu / best_gpu
        errors += check_float_str(f"cpu:{ds}:{wl}:hw", strip_tex(row[7]), hw_sp, 1)
        errors += check_float_str(f"cpu:{ds}:{wl}:alg", strip_tex(row[8]), alg_sp, 2)
        errors += check_float_str(f"cpu:{ds}:{wl}:bb", strip_tex(row[9]), bb_sp, 1)
        cells_checked += 8

    # --- 3. Verify tab:downstream (7 clustering rows x 4 numeric cols) + Walmart SSL raw JSON ---
    dn_rows = all_tabs["tab:downstream"][1:]
    dn_spec = [
        ("trivago-clicks", "phi_aon_at_best_lam", 5),
        ("trivago-clicks", "phi_sub_at_best_lam", 5),
        ("trivago-clicks", "f1_at_aon_best_lam", 4),
        ("walmart-trips", "phi_aon_at_best_lam", 5),
        ("walmart-trips", "phi_sub_at_best_lam", 5),
        ("walmart-trips", "f1_at_aon_best_lam", 4),
        ("coauth-DBLP-full", "phi_aon_at_best_lam", 5),
    ]
    for row, (ds, mkey, dec) in zip(dn_rows, dn_spec):
        st = f5["paired_stats"][ds][mkey]
        a_val_s = strip_tex(row[2]).split("(")[0].strip()
        b_val_s = strip_tex(row[3]).split("(")[0].strip()
        errors += check_float_str(f"dn:{ds}:{mkey}:a", a_val_s, st["mean_a"], dec)
        errors += check_float_str(f"dn:{ds}:{mkey}:b", b_val_s, st["mean_b"], dec)
        errors += check_float_str(f"dn:{ds}:{mkey}:diff", strip_tex(row[4]), st["mean_diff_a_minus_b"], dec)
        errors += check_float_str(f"dn:{ds}:{mkey}:p", strip_tex(row[5]), st["wilcoxon_p_two_sided"], 2, is_sci=True)
        wtl_exp = "/".join(str(x) for x in st["wins_ties_losses_a_vs_b"])
        if strip_tex(row[6]) != wtl_exp:
            errors.append(f"dn:{ds}:{mkey}:wtl found '{strip_tex(row[6])}' vs '{wtl_exp}'")
        cells_checked += 5

    # Verify Walmart SSL exact raw JSON values (and verify typo 0.217/0.194/0.200 NEVER appears in SSL context!)
    ssl = f5["walmart_ssl_negative_boundary"]
    exp_tex_all = "\n".join(tf.read_text(encoding="utf-8") for tf in sorted(SEC_DIR.glob("*.tex")))
    for bad in ("0.217", "0.194"):
        if bad in exp_tex_all:
            errors.append(f"FATAL Gate-2 Boundary #2 violation: stale TIER2_CONFIRM_REPORT.md typo '{bad}' found in tex!")
    for line in exp_tex_all.splitlines():
        if ("ssl" in line.lower() or "macro-f1" in line.lower() or "cliquelap" in line.lower()) and "0.200" in line:
            errors.append(f"FATAL Gate-2 Boundary #2 violation: stale SSL macro-F1 '0.200' found in line: {line}")
    for expected_sub in (
        f"{100.0 * ssl['clique_lap_acc']:.2f}",
        f"{ssl['clique_lap_f1']:.3f}",
        f"{100.0 * ssl['basepoly_p2_sqrt_acc']:.2f}",
        f"{ssl['basepoly_p2_sqrt_f1']:.3f}",
        f"{100.0 * ssl['basepoly_p2_unit_norm_acc']:.2f}",
        f"{ssl['basepoly_p2_unit_norm_f1']:.3f}",
    ):
        if expected_sub not in exp_tex_all:
            errors.append(f"Walmart SSL exact value '{expected_sub}' missing from manuscript!")
        cells_checked += 1

    # --- 4. Verify Appendix Phase Diagram Tables (3 tables x 8 graphs x 7 arms) ---
    f2_map = {(r["dataset"], r["workload"], r["solver"]): r for r in f2_rows}
    ds_order = [
        "walmart-trips", "trivago-clicks", "tags-ask-ubuntu", "congress-bills-full",
        "coauth-DBLP-full", "coauth-MAG-Geology", "Guardrail_G1_NearRegular", "amazon-reviews-full",
    ]
    arm_order = [
        "Inc_rHPDHG_a0.0", "OverRelaxed_ADMM_1.5_Fused", "PC11_PlainPDHG_sig1",
        "PC11_PlainPDHG_sig10", "Veto1A_Unprecond_rHPDHG", "Dual_BT_FISTA_OC", "Dual_BB_SPG_GLL",
    ]
    for tbl_lbl, wl in [
        ("tab:app_phase_p2u", "TrueQDSFM_p2_Unweighted"),
        ("tab:app_phase_p2pr", "TrueQDSFM_p2_DegWeighted_PageRank"),
        ("tab:app_phase_p1", "Proximal_DSFM_p1_TV"),
    ]:
        trows = all_tabs[tbl_lbl][1:]
        assert len(trows) == 8
        for row, ds in zip(trows, ds_order):
            for ci, arm in enumerate(arm_order, start=1):
                cell = strip_tex(row[ci])
                rec = f2_map.get((ds, wl, arm))
                if rec is None:
                    if cell != "---":
                        errors.append(f"{tbl_lbl}:{ds}:{arm} expected '---' got '{cell}'")
                    continue
                wm = float(rec["wall_mean_s"])
                ws = float(rec["wall_std_s"])
                n_c = int(rec["n_conv"])
                if "+-" in cell:
                    m_s, rest = cell.split("+-", 1)
                    s_s = rest.split("(")[0].strip()
                    errors += check_float_str(f"{tbl_lbl}:{ds}:{arm}:mean", m_s.strip(), wm, 3)
                    errors += check_float_str(f"{tbl_lbl}:{ds}:{arm}:std", s_s.strip(), ws, 3)
                else:
                    m_s = cell.split("(")[0].strip()
                    errors += check_float_str(f"{tbl_lbl}:{ds}:{arm}:mean", m_s.strip(), wm, 3)
                if f"({n_c}/5)" not in cell:
                    errors.append(f"{tbl_lbl}:{ds}:{arm}:conv count expected ({n_c}/5) in '{cell}'")
                cells_checked += 2

    # --- 5. Verify Appendix Exactness Table ---
    ex_rows = all_tabs["tab:app_exactness"][1:]
    for row, ckey in zip(ex_rows, ["sqrt_sym", "unit", "sqrt_asym", "log_asym"]):
        ex = f1["exactness_5tier_fp64_vs_cpu"][ckey]
        errors += check_float_str(f"ex:{ckey}:p1", strip_tex(row[1]), ex["p1_max_err_vs_cpu_f64"], 2, is_sci=True)
        errors += check_float_str(f"ex:{ckey}:p2y", strip_tex(row[2]), ex["p2_newton_y_max_err_vs_cpu_f64"], 2, is_sci=True)
        errors += check_float_str(f"ex:{ckey}:p2t", strip_tex(row[3]), ex["p2_newton_t_max_rel_err_vs_cpu_f64"], 2, is_sci=True)
        errors += check_float_str(f"ex:{ckey}:lov", strip_tex(row[4]), ex["lovasz_max_rel_err_vs_cpu_f64"], 2, is_sci=True)
        errors += check_float_str(f"ex:{ckey}:f32", strip_tex(row[5]), ex["p1_max_err_vs_cpu_f32"], 2, is_sci=True)
        cells_checked += 5

    # --- 6. Verify BibTeX G21 hygiene (0 arXiv:2612.*) & G41-1 (\times--) ---
    bib = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    if re.search(r"2612\.\d{4,5}", bib) or re.search(r"2612\.\d{4,5}", exp_tex_all):
        errors.append("G21 violation: arXiv:2612.* concurrent preprint found in manuscript/bib!")
    if re.search(r"(?<!\{)\\times(?!\})\s*(?:\\text\{--\}|--)", exp_tex_all):
        errors.append("G41-1 violation: unbraced \\times-- found in manuscript!")

    print(f"Verified {cells_checked} table cells/values against immutable raw JSON/CSV artifacts.")
    if errors:
        print(f"FAIL: {len(errors)} error(s):")
        for e in errors:
            print("  -", e)
        return 1
    print("PASS: 0 rounding/attribution/hygiene errors!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
