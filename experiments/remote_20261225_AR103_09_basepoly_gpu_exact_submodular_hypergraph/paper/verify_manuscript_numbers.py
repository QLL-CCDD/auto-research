#!/usr/bin/env python3
"""G41-3 full 12/12-table single-rounding & forensic audit verifier for BasePoly-GPU manuscript.

Parses EVERY \\begin{tabular}...\\end{tabular} across sections/*.tex (all 12 tables:
Tables 1-3 in main text + Tables 4-12 in Appendix) and verifies EVERY numeric cell by
single-rounding directly from the frozen JSON/CSV source artifacts, plus verifies G13/G21/G41
hygiene (zero arXiv:2612.*, 15/15 @misc howpublished arXiv IDs, zero ModelArts blind-review
leaks, zero unbraced \\times--, and exact Walmart SSL raw-JSON correction).
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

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
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\times", "x").replace("\\pm", "+-").replace("\\,", " ").replace("\\;", " ")
    s = s.replace("\\sim", "~").replace("\\infty", "inf").replace("{", "").replace("}", "").replace("\\", "").strip()
    return s


def parse_tabulars(tex_path: Path) -> list[tuple[str, list[list[str]]]]:
    raw = tex_path.read_text(encoding="utf-8")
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
        clean = found_str.replace("x", "").replace(">", "").replace("s", "").replace("%", "").replace(",", "").replace("~", "").strip()
        exp_s = f"{expected_val:.{decimals}f}"
        if expected_val > 0 and clean.startswith("+"):
            exp_s = "+" + exp_s
        if clean != exp_s:
            errs.append(f"{label}: rounding mismatch found='{clean}' vs single-rounded '{exp_s}' (raw={expected_val})")
    return errs


def check_int_str(label: str, found_str: str, expected_val: int) -> list[str]:
    clean = found_str.replace(",", "").strip()
    if clean != str(expected_val):
        return [f"{label}: int mismatch found='{clean}' vs '{expected_val}'"]
    return []


def main() -> int:
    rw = load_json(RES_DIR / "stage0b_gate1_rework.json")
    p1m = load_json(RES_DIR / "part1_main.json")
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

    expected_tables = {
        "tab:hw_scaling", "tab:cpu_decomp", "tab:downstream",
        "tab:app_exactness", "tab:app_kernels", "tab:app_phase_p2u",
        "tab:app_phase_p2pr", "tab:app_phase_p1", "tab:app_amz90",
        "tab:app_vbk", "tab:app_ci", "tab:app_datasets",
    }
    assert set(all_tabs.keys()) == expected_tables, f"Table set mismatch: {set(all_tabs.keys()) ^ expected_tables}"
    print(f"Parsed all {len(all_tabs)}/12 tables: {sorted(all_tabs.keys())}")

    errors: list[str] = []
    cells_checked = 0

    # --- Table 1: tab:hw_scaling (12 rows x 7 numeric cols = 84 cells) ---
    hw_rows = all_tabs["tab:hw_scaling"][1:]
    assert len(hw_rows) == 12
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
        errors += check_float_str(f"T1:{ds}:{wl}:4090_f64", strip_tex(row[2]), rec["rtx4090_pure_f64_s"], 2)
        errors += check_float_str(f"T1:{ds}:{wl}:4090_ws", strip_tex(row[3]), rec["rtx4090_ws32_f64_s"], 2)
        errors += check_float_str(f"T1:{ds}:{wl}:4090_gain", strip_tex(row[4]), rec["rtx4090_ws_speedup"], 2)
        errors += check_float_str(f"T1:{ds}:{wl}:a100_f64", strip_tex(row[5]), rec["a100_pure_f64_s"], 2)
        errors += check_float_str(f"T1:{ds}:{wl}:a100_ws", strip_tex(row[6]), rec["a100_ws32_f64_s"], 2)
        a100_vs_4090 = rec["rtx4090_pure_f64_s"] / rec["a100_ws32_f64_s"]
        errors += check_float_str(f"T1:{ds}:{wl}:4090_over_a100ws", strip_tex(row[7]), a100_vs_4090, 2)
        errors += check_float_str(f"T1:{ds}:{wl}:gap", strip_tex(row[8]), rec["rtx4090_ws32_f64_gap"], 2, is_sci=True)
        cells_checked += 7

    # --- Table 2: tab:cpu_decomp (12 rows x 8 numeric cols = 96 cells) ---
    cpu_rows = all_tabs["tab:cpu_decomp"][1:]
    assert len(cpu_rows) == 12
    for row, rec in zip(cpu_rows, f4["cpu_vs_gpu_rows"]):
        ds, wl = rec["dataset"], rec["workload"]
        errors += check_float_str(f"T2:{ds}:{wl}:32t", strip_tex(row[2]), rec["cpu_32t_s"], 2)
        it_exp = f"{rec['cpu_32t_iters']} / {rec['cpu_32t_iters']}"
        if strip_tex(row[3]) != it_exp:
            errors.append(f"T2:{ds}:{wl}:iters found '{strip_tex(row[3])}' vs '{it_exp}'")
        if rec["cpu_1t_s"] is not None:
            errors += check_float_str(f"T2:{ds}:{wl}:1t", strip_tex(row[4]), rec["cpu_1t_s"], 2)
        errors += check_float_str(f"T2:{ds}:{wl}:gpu_inc", strip_tex(row[5]), rec["gpu_inc0_s"], 3)
        errors += check_float_str(f"T2:{ds}:{wl}:gpu_admm", strip_tex(row[6]), rec["gpu_fused_admm_s"], 3)
        hw_sp = rec["cpu_32t_s"] / rec["gpu_inc0_s"]
        best_gpu = min(rec["gpu_inc0_s"], rec["gpu_fused_admm_s"])
        alg_sp = rec["gpu_inc0_s"] / best_gpu
        best_cpu = rec["cpu_32t_s"] if rec["cpu_1t_s"] is None else min(rec["cpu_32t_s"], rec["cpu_1t_s"])
        bb_sp = best_cpu / best_gpu
        errors += check_float_str(f"T2:{ds}:{wl}:hw", strip_tex(row[7]), hw_sp, 1)
        errors += check_float_str(f"T2:{ds}:{wl}:alg", strip_tex(row[8]), alg_sp, 2)
        errors += check_float_str(f"T2:{ds}:{wl}:bb", strip_tex(row[9]), bb_sp, 1)
        cells_checked += 8

    # --- Table 3: tab:downstream (7 rows x 5 cols) + Walmart SSL raw JSON ---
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
    assert len(dn_rows) == 7
    for row, (ds, mkey, dec) in zip(dn_rows, dn_spec):
        st = f5["paired_stats"][ds][mkey]
        a_val_s = strip_tex(row[2]).split("(")[0].strip()
        b_val_s = strip_tex(row[3]).split("(")[0].strip()
        errors += check_float_str(f"T3:{ds}:{mkey}:a", a_val_s, st["mean_a"], dec)
        errors += check_float_str(f"T3:{ds}:{mkey}:b", b_val_s, st["mean_b"], dec)
        errors += check_float_str(f"T3:{ds}:{mkey}:diff", strip_tex(row[4]), st["mean_diff_a_minus_b"], dec)
        errors += check_float_str(f"T3:{ds}:{mkey}:p", strip_tex(row[5]), st["wilcoxon_p_two_sided"], 2, is_sci=True)
        wtl_exp = "/".join(str(x) for x in st["wins_ties_losses_a_vs_b"])
        if strip_tex(row[6]) != wtl_exp:
            errors.append(f"T3:{ds}:{mkey}:wtl found '{strip_tex(row[6])}' vs '{wtl_exp}'")
        cells_checked += 5

    # --- Table 4: tab:app_exactness (4 rows x 5 cols + 2 Clarabel pairs) ---
    ex_rows = all_tabs["tab:app_exactness"][1:]
    assert len(ex_rows) == 4
    for row, ckey in zip(ex_rows, ["sqrt_sym", "unit", "sqrt_asym", "log_asym"]):
        ex = f1["exactness_5tier_fp64_vs_cpu"][ckey]
        errors += check_float_str(f"T4:{ckey}:p1", strip_tex(row[1]), ex["p1_max_err_vs_cpu_f64"], 2, is_sci=True)
        errors += check_float_str(f"T4:{ckey}:p2y", strip_tex(row[2]), ex["p2_newton_y_max_err_vs_cpu_f64"], 2, is_sci=True)
        errors += check_float_str(f"T4:{ckey}:p2t", strip_tex(row[3]), ex["p2_newton_t_max_rel_err_vs_cpu_f64"], 2, is_sci=True)
        errors += check_float_str(f"T4:{ckey}:lov", strip_tex(row[4]), ex["lovasz_max_rel_err_vs_cpu_f64"], 2, is_sci=True)
        errors += check_float_str(f"T4:{ckey}:f32", strip_tex(row[5]), ex["p1_max_err_vs_cpu_f32"], 2, is_sci=True)
        cells_checked += 5
        if ckey in ("sqrt_sym", "unit"):
            c_arm = cl["cuts"][ckey]["arms"]["Inc_rHPDHG_a0"]
            parts = [p.strip() for p in strip_tex(row[6]).split("/")]
            errors += check_float_str(f"T4:{ckey}:clarabel_obj", parts[0], c_arm["obj_diff_vs_clarabel"], 2, is_sci=True)
            errors += check_float_str(f"T4:{ckey}:clarabel_x", parts[1], c_arm["x_linf_vs_clarabel"], 2, is_sci=True)
            cells_checked += 2

    # --- Table 5: tab:app_kernels (Part A: 4 rows x 11 values; Part B: 4 rows x 11 values) ---
    k_rows = all_tabs["tab:app_kernels"]
    # Header A = k_rows[0], Data A = k_rows[1:5], Header B = k_rows[5], Data B = k_rows[6:10]
    assert len(k_rows) == 10, f"tab:app_kernels expected 10 rows (2 headers + 8 data), got {len(k_rows)}"
    for row, rec in zip(k_rows[1:5], f1["throughput_vs_lb_torchisotonic"]):
        wl = rec["workload"]
        errors += check_float_str(f"T5A:{wl}:csr_p1_64", strip_tex(row[1]), rec["csr_p1_f64_ms"], 3)
        errors += check_float_str(f"T5A:{wl}:lb_64", strip_tex(row[2]), rec["lb_ti_p1_f64_ms"], 3)
        errors += check_float_str(f"T5A:{wl}:sp_64", strip_tex(row[3]), rec["speedup_p1_f64"], 2)
        errors += check_float_str(f"T5A:{wl}:csr_p1_32", strip_tex(row[4]), rec["csr_p1_f32_ms"], 3)
        errors += check_float_str(f"T5A:{wl}:lb_32", strip_tex(row[5]), rec["lb_ti_p1_f32_exact_ms"], 3)
        errors += check_float_str(f"T5A:{wl}:sp_32", strip_tex(row[6]), rec["speedup_p1_f32_exact"], 2)
        errors += check_float_str(f"T5A:{wl}:csr_p2_64", strip_tex(row[7]), rec["csr_p2_newton_f64_ms"], 3)
        ss_ms = [p.strip() for p in strip_tex(row[8]).split("/")]
        errors += check_float_str(f"T5A:{wl}:lb_p2_ss", ss_ms[0], rec["lb_ti_p2_ss_ms"], 3)
        errors += check_float_str(f"T5A:{wl}:lb_p2_ms", ss_ms[1], rec["lb_ti_p2_ms_ms"], 3)
        g_ss_ms = [p.strip() for p in strip_tex(row[9]).split("/")]
        errors += check_float_str(f"T5A:{wl}:sp_p2_ss", g_ss_ms[0], rec["speedup_p2_ss"], 2)
        errors += check_float_str(f"T5A:{wl}:sp_p2_ms", g_ss_ms[1], rec["speedup_p2_ms"], 2)
        cells_checked += 11

    kb_order = ["congress-bills-full", "coauth-MAG-Geology", "coauth-DBLP-full", "amazon-reviews-full"]
    for row, ds in zip(k_rows[6:10], kb_order):
        k4 = t2_4["section_b1_4090_fp32_warmstart"]["datasets"][ds]["kernel_ms"]
        ka = t2_a["datasets"][ds]["kernel_ms"]
        errors += check_float_str(f"T5B:{ds}:4090_p1_64", strip_tex(row[1]), k4["p1_f64_ms"], 3)
        errors += check_float_str(f"T5B:{ds}:4090_p1_32", strip_tex(row[2]), k4["p1_f32_ms"], 3)
        errors += check_float_str(f"T5B:{ds}:4090_p1_sp", strip_tex(row[3]), k4["p1_f32_speedup"], 2)
        errors += check_float_str(f"T5B:{ds}:4090_p2_64", strip_tex(row[4]), k4["p2_newton_f64_ms"], 3)
        errors += check_float_str(f"T5B:{ds}:4090_p2_32", strip_tex(row[5]), k4["p2_newton_f32_ms"], 3)
        errors += check_float_str(f"T5B:{ds}:4090_p2_sp", strip_tex(row[6]), k4["p2_newton_f32_speedup"], 2)
        a_p1 = [p.strip() for p in strip_tex(row[7]).split("/")]
        errors += check_float_str(f"T5B:{ds}:a100_p1_64", a_p1[0], ka["p1_f64_ms"], 3)
        errors += check_float_str(f"T5B:{ds}:a100_p1_32", a_p1[1], ka["p1_f32_ms"], 3)
        a_p2 = [p.strip() for p in strip_tex(row[8]).split("/")]
        errors += check_float_str(f"T5B:{ds}:a100_p2_64", a_p2[0], ka["p2_newton_f64_ms"], 3)
        errors += check_float_str(f"T5B:{ds}:a100_p2_32", a_p2[1], ka["p2_newton_f32_ms"], 3)
        a_vs_4 = k4["p2_newton_f64_ms"] / ka["p2_newton_f64_ms"]
        errors += check_float_str(f"T5B:{ds}:a100_vs_4090_p2", strip_tex(row[9]), a_vs_4, 2)
        cells_checked += 11

    # --- Tables 6-8: Appendix Phase Diagram Tables (3 tables x 8 graphs x 7 arms) ---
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

    # --- Table 9: tab:app_amz90 (3 workloads x 8 arms x 2 + peak VRAM row) ---
    a90_rows = all_tabs["tab:app_amz90"][1:]
    assert len(a90_rows) == 4
    amz90 = rw["section_a1_fused_admm_and_amz90"]["amazon_reviews_90s"]
    amz_arms = [
        "Inc_rHPDHG_a0.0", "Inc_rHPDHG_a0.5", "OverRelaxed_ADMM_1.5_Fused",
        "PC11_PlainPDHG_sig1", "PC11_PlainPDHG_sig10", "Veto1A_Unprecond_rHPDHG",
        "Dual_BT_FISTA_OC", "Dual_BB_SPG_GLL",
    ]
    for row, wl in zip(a90_rows[:3], ["TrueQDSFM_p2_Unweighted", "TrueQDSFM_p2_DegWeighted_PageRank", "Proximal_DSFM_p1_TV"]):
        for ci, arm in enumerate(amz_arms, start=1):
            rec = amz90[wl][arm]
            t_s, g_s = [p.strip() for p in strip_tex(row[ci]).split("/")]
            errors += check_float_str(f"T9:{wl}:{arm}:time", t_s, rec["time_s"], 2)
            if "e" in g_s:
                errors += check_float_str(f"T9:{wl}:{arm}:gap", g_s, rec["best_rel_gap"], 2, is_sci=True)
            else:
                errors += check_float_str(f"T9:{wl}:{arm}:gap", g_s, rec["best_rel_gap"], 2)
            cells_checked += 2
    vram_row = a90_rows[3]
    for ci, arm in enumerate(amz_arms, start=1):
        v_raw = amz90["TrueQDSFM_p2_Unweighted"][arm]["peak_vram_gib"]
        cell = strip_tex(vram_row[ci]).split("(")[0].strip()
        errors += check_float_str(f"T9:vram:{arm}", cell, v_raw, 2)
        cells_checked += 1
        if arm == "OverRelaxed_ADMM_1.5_Fused":
            p1_v = amz90["Proximal_DSFM_p1_TV"][arm]["peak_vram_gib"]
            m_p1 = re.search(r"\((\d+\.\d+)\s*p=1\)", strip_tex(vram_row[ci]))
            assert m_p1, f"T9 ADMM p=1 VRAM missing: {strip_tex(vram_row[ci])}"
            errors += check_float_str("T9:vram:admm_p1", m_p1.group(1), p1_v, 2)
            cells_checked += 1

    # --- Table 10: tab:app_vbk (4 rows: edges, RAM, VBK tot/solve, GPU time, gap/diff, speedups) ---
    vbk_rows = all_tabs["tab:app_vbk"][1:]
    assert len(vbk_rows) == 4
    vp = f4["vbk_scale1e8_parity"]
    vt = p1m["part1e_amazon_reviews_and_vbk_cliff"]["vbk_crossover_table"]
    for idx, ds in enumerate(["walmart-trips", "trivago-clicks"]):
        row = vbk_rows[idx]
        rec = vp[ds]
        errors += check_int_str(f"T10:{ds}:edges", strip_tex(row[1]), rec["vbk"]["n_directed_edges"])
        errors += check_float_str(f"T10:{ds}:ram", strip_tex(row[2]).replace("MB", ""), rec["vbk"]["est_graph_mb"], 1)
        tot_s, sol_s = [p.strip() for p in strip_tex(row[3]).split("/")]
        errors += check_float_str(f"T10:{ds}:vbk_tot", tot_s, rec["vbk"]["total_s"], 2)
        errors += check_float_str(f"T10:{ds}:vbk_sol", sol_s, rec["vbk"]["solve_s"], 2)
        errors += check_float_str(f"T10:{ds}:gpu_s", strip_tex(row[4]), rec["gpu_inc_rhpdhg_s"], 3)
        g_s, d_s = [p.strip() for p in strip_tex(row[5]).split("/")]
        errors += check_float_str(f"T10:{ds}:gap", g_s, rec["gpu_disc_gap"], 2, is_sci=True)
        errors += check_float_str(f"T10:{ds}:rel_diff", d_s, rec["rel_obj_diff_vs_vbk"], 2, is_sci=True)
        sp_tot, sp_sol = [p.strip() for p in strip_tex(row[6]).split("/")]
        errors += check_float_str(f"T10:{ds}:sp_tot", sp_tot, rec["speedup_vs_vbk_total"], 2)
        errors += check_float_str(f"T10:{ds}:sp_sol", sp_sol, rec["speedup_vs_vbk_solve"], 2)
        cells_checked += 9
    # Row 2: congress-bills
    cb_row = vbk_rows[2]
    cb_v = vt["congress-bills-full"]["sqrt_sym_strictly_concave"]["vbk_dinic"]
    cb_g = vt["congress-bills-full"]["sqrt_sym_strictly_concave"]["basepoly_gpu_dsfm"]
    errors += check_int_str("T10:congress:edges", strip_tex(cb_row[1]), cb_v["n_directed_edges"])
    errors += check_float_str("T10:congress:ram", strip_tex(cb_row[2]).replace("MB", ""), cb_v["est_graph_mb"], 0)
    errors += check_float_str("T10:congress:gpu_s", strip_tex(cb_row[4]), cb_g["time_s"], 3)
    cells_checked += 3
    # Row 3: amazon-reviews
    amz_row = vbk_rows[3]
    amz_v = vt["amazon-reviews"]["sqrt_sym_strictly_concave"]["vbk_dinic"]
    d4 = f3["amazon_reviews_discrete_dsfm_90s_4090"]
    da = f3["amazon_reviews_discrete_dsfm_300s_a100"]
    errors += check_int_str("T10:amazon:edges", strip_tex(amz_row[1]), amz_v["n_directed_edges"])
    errors += check_float_str("T10:amazon:ram_gib", strip_tex(amz_row[2]).replace("GiB", ""), amz_v["est_graph_gb"], 0)
    g4_s, ga_s = [p.split("(")[0].strip() for p in strip_tex(amz_row[4]).split("/")]
    errors += check_float_str("T10:amazon:4090_s", g4_s, d4["time_s"], 2)
    errors += check_float_str("T10:amazon:a100_s", ga_s, da["time_s"], 2)
    gp4, gpa = [p.replace("rel.", "").strip() for p in strip_tex(amz_row[5]).split("/")]
    errors += check_float_str("T10:amazon:4090_gap", gp4, 100.0 * d4["rel_disc_gap"], 3)
    errors += check_float_str("T10:amazon:a100_gap", gpa, 100.0 * da["rel_disc_gap"], 3)
    cells_checked += 6

    # --- Table 11: tab:app_ci (7 rows x 5 numeric values: diff, CI lo/hi, max_gap@lam*, grid_worst) ---
    ci_rows = all_tabs["tab:app_ci"][1:]
    assert len(ci_rows) == 7
    grid_by = {(r["dataset"], float(r["lambda"])): r["max_gap"] for r in f5["grid_rows"] if r["method"] == "BasePoly_p2_sqrt_sym"}
    grid_worst = {}
    for ds in ("trivago-clicks", "walmart-trips", "coauth-DBLP-full"):
        grid_worst[ds] = max(v for (d, _), v in grid_by.items() if d == ds)
    for row, (ds, mkey, _) in zip(ci_rows, dn_spec):
        st = f5["paired_stats"][ds][mkey]
        errors += check_float_str(f"T11:{ds}:{mkey}:diff", strip_tex(row[2]), st["mean_diff_a_minus_b"], 5)
        ci_s = strip_tex(row[3]).strip("[]")
        lo_s, hi_s = [p.strip() for p in ci_s.split(",")]
        errors += check_float_str(f"T11:{ds}:{mkey}:ci_lo", lo_s, st["bootstrap_95ci"][0], 5)
        errors += check_float_str(f"T11:{ds}:{mkey}:ci_hi", hi_s, st["bootstrap_95ci"][1], 5)
        gl_s, gw_s = [p.strip() for p in strip_tex(row[4]).split("/")]
        errors += check_float_str(f"T11:{ds}:{mkey}:gap_lam", gl_s, grid_by[(ds, float(st["lam_method"]))], 2, is_sci=True)
        errors += check_float_str(f"T11:{ds}:{mkey}:gap_worst", gw_s, grid_worst[ds], 2, is_sci=True)
        cells_checked += 5

    # --- Table 12: tab:app_datasets (8 rows x 6 stats = 48 cells) ---
    ds_rows = all_tabs["tab:app_datasets"][1:]
    assert len(ds_rows) == 8
    ds_tab_order = [
        "walmart-trips", "trivago-clicks", "tags-ask-ubuntu", "congress-bills-full",
        "coauth-MAG-Geology", "coauth-DBLP-full", "amazon-reviews-full", "Guardrail_G1_NearRegular",
    ]
    b2_ds = t2_4["section_b2_7graphs_5seeds"]["datasets"]
    for row, ds in zip(ds_rows, ds_tab_order):
        st = b2_ds[ds]["stats"]
        errors += check_int_str(f"T12:{ds}:N", strip_tex(row[1]), st["N"])
        errors += check_int_str(f"T12:{ds}:R", strip_tex(row[2]), st["R"])
        errors += check_int_str(f"T12:{ds}:nnz", strip_tex(row[3]), st["nnz"])
        errors += check_float_str(f"T12:{ds}:k_med", strip_tex(row[4]), st["k_med"], 1)
        errors += check_int_str(f"T12:{ds}:k_max", strip_tex(row[5]), st["k_max"])
        errors += check_float_str(f"T12:{ds}:skew", strip_tex(row[6]), st["d_max_over_d_mean"], 1)
        cells_checked += 6

    # --- Hygiene & Gate 2 Boundary Checks ---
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

    if "modelarts" in exp_tex_all.lower():
        errors.append("Blind-review leak: 'ModelArts' found in sections/*.tex!")

    bib = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    if re.search(r"2612\.\d{4,5}", bib) or re.search(r"2612\.\d{4,5}", exp_tex_all):
        errors.append("G21 violation: arXiv:2612.* concurrent preprint found in manuscript/bib!")
    if re.search(r"(?<!\{)\\times(?!\})\s*(?:\\text\{--\}|--)", exp_tex_all):
        errors.append("G41-1 violation: unbraced \\times-- found in manuscript!")
    # Check every @misc entry has howpublished with arXiv ID
    misc_blocks = re.findall(r"@misc\{([^,]+),(.*?)\n\}", bib, re.S)
    assert len(misc_blocks) == 15, f"Expected 15 @misc entries, got {len(misc_blocks)}"
    for key, body in misc_blocks:
        if not re.search(r"howpublished\s*=\s*\{arXiv preprint arXiv:\d{4}\.\d{4,5}\}", body):
            errors.append(f"P0-4 violation: @misc{{{key}}} missing howpublished arXiv ID!")

    print(f"Verified ALL 12/12 tables ({cells_checked} cells/values) + hygiene against immutable raw JSON/CSV artifacts.")
    if errors:
        print(f"FAIL: {len(errors)} error(s):")
        for e in errors:
            print("  -", e)
        return 1
    print("PASS: 0 rounding/attribution/hygiene errors across all 12/12 tables!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
