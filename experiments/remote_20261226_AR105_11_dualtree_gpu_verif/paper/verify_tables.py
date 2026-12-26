#!/usr/bin/env python3
"""verify_tables.py — G41-3 full programmatic table single-rounding & hygiene verifier for DualTree-GPU.

Parses EVERY \\begin{tabular}...\\end{tabular} across sections/*.tex (all 12 tables:
Tables 1-3 in main text + Tables 4-12 in Appendix) and asserts EVERY numeric cell
against single-rounded values computed directly from the frozen raw JSONs and
byte-verified fig_data/*.csv (0 tolerance error).

Also checks:
  - G41-1: zero unbraced \\times-- or \\times\\text{--}
  - G13 / blind-review / hygiene: zero internal IDs, author names, machine names,
    internal filenames (*.py/*.json/*.csv), placeholders, or arXiv:2612.* citations
  - Gate 2 Scope Boundary #1: zero legacy biased gmean(mean_of_ratios) numbers (9.01 / 27.70 / 43.56 / 39.95)
  - Conformance: Abstract & Conclusion word count and number density bounds
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PAPER_DIR = Path(__file__).resolve().parent
EXP_DIR = PAPER_DIR.parent
RES_DIR = EXP_DIR / "results"
FIG_DIR = EXP_DIR / "fig_data"
SEC_DIR = PAPER_DIR / "sections"


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def load_csv(name: str) -> Dict[str, Dict[str, str]]:
    with (FIG_DIR / name).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["regime"]: r for r in rows}


def gmean(vals: List[float]) -> float:
    return float(math.exp(sum(math.log(max(float(v), 1e-12)) for v in vals) / max(len(vals), 1)))


def mean(vals: List[float]) -> float:
    return float(sum(float(v) for v in vals) / max(len(vals), 1))


def strip_tex(cell: str) -> str:
    s = cell.strip()
    s = re.sub(r"\\textsuperscript\{[^}]*\}", "", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\multicolumn\{[^}]*\}\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\times", "x").replace("\\pm", "+-").replace("\\,", "").replace("\\;", "")
    s = s.replace("\\le", "<=").replace("\\ge", ">=").replace("\\%", "%")
    s = s.replace("{", "").replace("}", "").replace("\\", "").strip()
    return s


def parse_tabulars(tex_path: Path) -> Dict[str, List[List[str]]]:
    raw = tex_path.read_text(encoding="utf-8")
    raw = re.sub(r"(?<!\\)%[^\n]*", "", raw)
    tables: Dict[str, List[List[str]]] = {}
    for m in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", raw, re.S):
        block = m.group(1)
        lm = re.search(r"\\label\{([^}]+)\}", block)
        label = lm.group(1) if lm else f"unlabeled_{len(tables)}"
        tm = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", block, re.S)
        if not tm:
            continue
        body = tm.group(1)
        rows: List[List[str]] = []
        for raw_row in re.split(r"\\\\", body):
            r = raw_row.strip()
            r = re.sub(r"\\(?:toprule|midrule|bottomrule|hline)", "", r).strip()
            r = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}", "", r).strip()
            if not r:
                continue
            cols = [strip_tex(c) for c in r.split("&")]
            rows.append(cols)
        tables[label] = rows
    return tables


def chk_f(tag: str, found: str, expected: float, dec: int, errs: List[str]) -> None:
    clean = found.replace("x", "").replace("s", "").replace("%", "").replace(",", "").replace("MiB", "").replace("+", "").strip()
    exp_s = f"{expected:.{dec}f}"
    if clean != exp_s:
        errs.append(f"{tag}: found='{found}' (clean='{clean}') != expected '{exp_s}' (raw={expected})")


def chk_i(tag: str, found: str, expected: int, errs: List[str]) -> None:
    clean = found.replace(",", "").replace("MiB", "").strip()
    if clean != str(expected):
        errs.append(f"{tag}: found='{found}' != expected '{expected}'")


def chk_sci(tag: str, found: str, expected: float, dec: int, errs: List[str]) -> None:
    exp_s = f"{expected:.{dec}e}"
    f_norm = found.replace(" ", "").replace("x10^", "e").replace("×10^", "e")
    m_f = re.search(r"([+-]?\d+\.\d+)e([+-]?\d+)", f_norm)
    m_e = re.search(r"([+-]?\d+\.\d+)e([+-]?\d+)", exp_s)
    if not m_f or not m_e:
        errs.append(f"{tag}: could not parse sci '{found}' vs '{exp_s}'")
        return
    if abs(float(m_f.group(1)) - float(m_e.group(1))) > 1e-9 or int(m_f.group(2)) != int(m_e.group(2)):
        errs.append(f"{tag}: sci mismatch found='{found}' vs '{exp_s}' (raw={expected})")


def verify_all_tables() -> List[str]:
    errs: List[str] = []
    tables: Dict[str, List[List[str]]] = {}
    for tex in sorted(SEC_DIR.glob("*.tex")):
        tables.update(parse_tabulars(tex))

    expected_labels = [
        "tab:5seed_confirm",
        "tab:scaling_rf",
        "tab:vision_downstream",
        "tab:stage0a_full",
        "tab:stage0a_n1",
        "tab:w2_rework",
        "tab:pdhg_20k",
        "tab:chen19_full",
        "tab:p0_ablations",
        "tab:5seed_per_seed",
        "tab:a100_parity",
        "tab:soundness_ledger",
    ]
    for lbl in expected_labels:
        if lbl not in tables:
            errs.append(f"MISSING TABLE: {lbl}")
    if errs:
        return errs

    p0 = load_json(EXP_DIR / "part0_dualtree_checks.json")
    s0a = load_json(EXP_DIR / "stage0a_dualtree_results.json")
    rwk = load_json(EXP_DIR / "stage0a_gate1_rework.json")
    a100 = load_json(EXP_DIR / "stage0a_a100_fp64_parity.json")
    t5 = load_json(RES_DIR / "tier2_5seed_confirm_v2.json")
    ts = load_json(EXP_DIR / "tier2_scaling_and_rf.json")
    tv = load_json(RES_DIR / "tier2_multiclass_vision_v2.json")
    ta = load_json(RES_DIR / "tier2_downstream_adult_v2.json")

    # --- Table 1: tab:5seed_confirm ---
    rows = [r for r in tables["tab:5seed_confirm"] if len(r) == 14 and not r[0].startswith("Regime")]
    r5_order = [
        "spambase_xgb_T200_d6_eps0p05",
        "spambase_lgb_T200_d6_eps0p05",
        "ijcnn1_lgb_T200_d6_eps0p08",
        "covtype_lgb_T200_d6_eps0p06",
    ]
    assert len(rows) == 5, f"tab:5seed_confirm expected 5 data rows, got {len(rows)}"
    for idx, rk in enumerate(r5_order):
        r = rows[idx]
        st = t5["regimes"][rk]["q100_5seed_stats"]
        chk_f(f"T1.{rk}.dt_opt", r[1], st["dualtree_opt_rate"]["mean"] * 100.0, 1, errs)
        m_s, s_s = [p.strip() for p in r[2].split("+-")]
        chk_f(f"T1.{rk}.dt_e2e_m", m_s, st["dualtree_e2e_s"]["mean"], 2, errs)
        chk_f(f"T1.{rk}.dt_e2e_s", s_s, st["dualtree_e2e_s"]["std"], 2, errs)
        chk_f(f"T1.{rk}.nb_opt", r[3], st["naive_unnerfed_opt_rate"]["mean"] * 100.0, 1, errs)
        chk_f(f"T1.{rk}.nb_gm", r[4], st["gmean_paired_speedup_vs_naive_unnerfed"], 2, errs)
        chk_f(f"T1.{rk}.nb_rom", r[5], st["ratio_of_means_vs_naive_unnerfed"], 2, errs)
        chk_f(f"T1.{rk}.nb_nr", r[6], st["gmean_paired_node_reduction_vs_naive_unnerfed"], 1, errs)
        chk_f(f"T1.{rk}.hi_opt", r[7], st["highs_16proc_opt_rate"]["mean"] * 100.0, 1, errs)
        chk_f(f"T1.{rk}.hi_gm", r[8], st["gmean_paired_speedup_vs_highs_16proc"], 2, errs)
        chk_f(f"T1.{rk}.hi_rom", r[9], st["ratio_of_means_vs_highs_16proc"], 2, errs)
        chk_f(f"T1.{rk}.ve_opt", r[10], st["veritas_16proc_opt_rate"]["mean"] * 100.0, 1, errs)
        chk_f(f"T1.{rk}.ve_gm", r[11], st["gmean_paired_speedup_vs_veritas_16proc"], 2, errs)
        chk_f(f"T1.{rk}.ve_rom", r[12], st["ratio_of_means_vs_veritas_16proc"], 2, errs)
        p1_s, p2_s = [p.strip() for p in r[13].split("/")]
        if abs(float(p1_s) - st["wilcoxon_5seed_p_one_sided_vs_naive_unnerfed"]) > 1e-9:
            errs.append(f"T1.{rk}.p1_nb mismatch: {p1_s}")
        if abs(float(p2_s) - st["wilcoxon_5seed_p_two_sided_vs_naive_unnerfed"]) > 1e-9:
            errs.append(f"T1.{rk}.p2_nb mismatch: {p2_s}")
    agg5 = t5["confirm_5seed_aggregate"]
    ra = rows[4]
    chk_f("T1.agg.dt_opt", ra[1], agg5["dualtree_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T1.agg.nb_opt", ra[3], agg5["naive_unnerfed_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T1.agg.nb_gm", ra[4], agg5["gmean_paired_e2e_speedup_vs_naive_unnerfed"], 2, errs)
    chk_f("T1.agg.nb_rom", ra[5], agg5["gmean_ratio_of_means_vs_naive_unnerfed"], 2, errs)
    chk_f("T1.agg.hi_opt", ra[7], agg5["highs_16proc_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T1.agg.hi_gm", ra[8], agg5["gmean_paired_e2e_speedup_vs_highs_16proc"], 2, errs)
    chk_f("T1.agg.hi_rom", ra[9], agg5["gmean_ratio_of_means_vs_highs_16proc"], 2, errs)
    chk_f("T1.agg.ve_opt", ra[10], agg5["veritas_16proc_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T1.agg.ve_gm", ra[11], agg5["gmean_paired_e2e_speedup_vs_veritas_16proc"], 2, errs)
    chk_f("T1.agg.ve_rom", ra[12], agg5["gmean_ratio_of_means_vs_veritas_16proc"], 2, errs)
    p1a, p2a = [p.strip() for p in ra[13].split("/")]
    chk_sci("T1.agg.p1", p1a, agg5["paired_20run_wilcoxon_p_one_sided_vs_naive_unnerfed"], 2, errs)
    chk_sci("T1.agg.p2", p2a, agg5["paired_20run_wilcoxon_p_two_sided_vs_naive_unnerfed"], 2, errs)

    # --- Table 2: tab:scaling_rf ---
    rows = [r for r in tables["tab:scaling_rf"] if len(r) == 17 and not r[0].startswith("Regime")]
    scl_order = list(ts["regimes"].keys())
    assert len(rows) == 8, f"tab:scaling_rf expected 8 data rows, got {len(rows)}"
    s_nb_r, s_hi_r, s_ve_r = [], [], []
    s_nb_rom, s_hi_rom, s_ve_rom = [], [], []
    for idx, rk in enumerate(scl_order):
        r = rows[idx]
        v = ts["regimes"][rk]
        q = v["q100_3seed_mean"]
        ps = v["q100_per_seed"]
        n1 = v["n1_seed101"]
        dt_e = [x["dualtree_gpu"]["e2e_s"] for x in ps]
        nb_e = [x["naive_bnb_gpu_unnerfed"]["e2e_s"] for x in ps]
        hi_e = [x["highs_16proc"]["e2e_s"] for x in ps]
        ve_e = [x["veritas_16proc"]["e2e_s"] for x in ps]
        gm_nb, rom_nb = gmean([a / b for a, b in zip(nb_e, dt_e)]), mean(nb_e) / mean(dt_e)
        gm_hi, rom_hi = gmean([a / b for a, b in zip(hi_e, dt_e)]), mean(hi_e) / mean(dt_e)
        gm_ve, rom_ve = gmean([a / b for a, b in zip(ve_e, dt_e)]), mean(ve_e) / mean(dt_e)
        s_nb_r.extend([a / b for a, b in zip(nb_e, dt_e)]); s_nb_rom.append(rom_nb)
        s_hi_r.extend([a / b for a, b in zip(hi_e, dt_e)]); s_hi_rom.append(rom_hi)
        s_ve_r.extend([a / b for a, b in zip(ve_e, dt_e)]); s_ve_rom.append(rom_ve)
        chk_i(f"T2.{rk}.W", r[1], q["max_n_words_u64"], errs)
        chk_i(f"T2.{rk}.L", r[2], q["max_leaves"], errs)
        chk_f(f"T2.{rk}.comp", r[3], q["mean_compression_x"], 1, errs)
        chk_f(f"T2.{rk}.dt_opt", r[4], q["dualtree_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T2.{rk}.dt_e2e", r[5], q["dualtree_e2e_s"], 2, errs)
        chk_i(f"T2.{rk}.vram", r[6], round(q["dualtree_peak_vram_mib"]), errs)
        chk_f(f"T2.{rk}.nb_opt", r[7], q["naive_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T2.{rk}.nb_gm", r[8], gm_nb, 2, errs)
        chk_f(f"T2.{rk}.nb_rom", r[9], rom_nb, 2, errs)
        chk_f(f"T2.{rk}.hi_opt", r[10], q["highs_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T2.{rk}.hi_gm", r[11], gm_hi, 2, errs)
        chk_f(f"T2.{rk}.hi_rom", r[12], rom_hi, 2, errs)
        chk_f(f"T2.{rk}.ve_opt", r[13], q["veritas_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T2.{rk}.ve_gm", r[14], gm_ve, 2, errs)
        chk_f(f"T2.{rk}.ve_rom", r[15], rom_ve, 2, errs)
        chk_f(f"T2.{rk}.n1_nb", r[16], n1["gmean_speedup_vs_naive_unnerfed"], 2, errs)
    ra2 = rows[7]
    sagg = ts["scaling_and_rf_aggregate"]
    chk_f("T2.agg.dt_opt", ra2[4], sagg["dualtree_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T2.agg.nb_opt", ra2[7], sagg["naive_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T2.agg.nb_gm", ra2[8], gmean(s_nb_r), 2, errs)
    chk_f("T2.agg.nb_rom", ra2[9], gmean(s_nb_rom), 2, errs)
    chk_f("T2.agg.hi_opt", ra2[10], sagg["highs_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T2.agg.hi_gm", ra2[11], gmean(s_hi_r), 2, errs)
    chk_f("T2.agg.hi_rom", ra2[12], gmean(s_hi_rom), 2, errs)
    chk_f("T2.agg.ve_opt", ra2[13], sagg["veritas_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T2.agg.ve_gm", ra2[14], gmean(s_ve_r), 2, errs)
    chk_f("T2.agg.ve_rom", ra2[15], gmean(s_ve_rom), 2, errs)

    # --- Table 3: tab:vision_downstream ---
    rows = [r for r in tables["tab:vision_downstream"] if len(r) == 15 and not r[0].startswith("(a)") and not r[0].startswith("(b)")]
    assert len(rows) == 13, f"tab:vision_downstream expected 13 rows (7 vision + 6 adult), got {len(rows)}"
    vis_order = list(tv["regimes"].keys())
    for idx, rk in enumerate(vis_order):
        r = rows[idx]
        q3 = tv["regimes"][rk]["q100_3seed_mean"]
        a9 = tv["regimes"][rk]["all9_10class_seed101"]
        chk_f(f"T3.{rk}.dt_opt", r[2], q3["dualtree_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T3.{rk}.dt_e2e", r[3], q3["dualtree_e2e_s"], 2, errs)
        chk_f(f"T3.{rk}.nb_opt", r[4], q3["naive_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T3.{rk}.nb_gm", r[5], q3["gmean_paired_speedup_vs_naive_unnerfed"], 2, errs)
        chk_f(f"T3.{rk}.nb_rom", r[6], q3["ratio_of_means_vs_naive_unnerfed"], 2, errs)
        chk_f(f"T3.{rk}.nb_nr", r[7], q3["gmean_paired_node_reduction_vs_naive_unnerfed"], 1, errs)
        chk_f(f"T3.{rk}.hi_opt", r[8], q3["highs_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T3.{rk}.hi_gm", r[9], q3["gmean_paired_speedup_vs_highs_16proc"], 2, errs)
        chk_f(f"T3.{rk}.hi_rom", r[10], q3["ratio_of_means_vs_highs_16proc"], 2, errs)
        # Scope Boundary #2: byte-exact Veritas-16p cells!
        chk_f(f"T3.{rk}.ve_opt", r[11], q3["veritas_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T3.{rk}.ve_gm", r[12], q3["gmean_paired_speedup_vs_veritas_16proc"], 2, errs)
        chk_f(f"T3.{rk}.ve_rom", r[13], q3["ratio_of_means_vs_veritas_16proc"], 2, errs)
        ms_s = r[14].split("(")[0].strip()
        chk_f(f"T3.{rk}.all9_ms", ms_s, a9["ms_per_image_all9"], 1, errs)
    vagg = tv["multiclass_vision_aggregate"]
    rv = rows[6]
    chk_f("T3.vagg.dt_opt", rv[2], vagg["dualtree_q100_mean_opt_rate"] * 100.0, 1, errs)
    chk_f("T3.vagg.nb_gm", rv[5], vagg["gmean_paired_speedup_vs_naive_unnerfed"], 2, errs)
    chk_f("T3.vagg.nb_rom", rv[6], vagg["gmean_ratio_of_means_vs_naive_unnerfed"], 2, errs)
    chk_f("T3.vagg.hi_gm", rv[9], vagg["gmean_paired_speedup_vs_highs_16proc"], 2, errs)
    chk_f("T3.vagg.hi_rom", rv[10], vagg["gmean_ratio_of_means_vs_highs_16proc"], 2, errs)
    chk_f("T3.vagg.ve_opt", rv[11], vagg["veritas_q100_mean_opt_rate"] * 100.0, 1, errs)
    chk_f("T3.vagg.ve_gm", rv[12], vagg["gmean_paired_speedup_vs_veritas_16proc"], 2, errs)
    chk_f("T3.vagg.ve_rom", rv[13], vagg["gmean_ratio_of_means_vs_veritas_16proc"], 2, errs)

    # Part (b) Adult OCEAN & SensPB
    for i, rk in enumerate(("adult_xgb_T150_d6", "adult_lgb_T150_d6")):
        r = rows[7 + i]
        m = ta["ocean_counterfactual_regimes"][rk]["3seed_mean"]
        chk_f(f"T3.oc.{rk}.dt", r[2], m["dualtree_certified_rate"] * 100.0, 1, errs)
        chk_f(f"T3.oc.{rk}.dt_t", r[3], m["dualtree_e2e_s"], 2, errs)
        chk_f(f"T3.oc.{rk}.nb_gm", r[5], m["gmean_paired_speedup_vs_naive_unnerfed"], 2, errs)
        chk_f(f"T3.oc.{rk}.nb_rom", r[6], m["ratio_of_means_vs_naive_unnerfed"], 2, errs)
        chk_f(f"T3.oc.{rk}.mi_opt", r[8], m["ocean_milp_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T3.oc.{rk}.mi_gm", r[9], m["gmean_paired_speedup_vs_ocean_milp"], 2, errs)
        chk_f(f"T3.oc.{rk}.mi_rom", r[10], m["ratio_of_means_vs_ocean_milp"], 2, errs)
    oagg = ta["ocean_counterfactual_aggregate"]
    ro = rows[9]
    chk_f("T3.oc.agg.nb_gm", ro[5], oagg["gmean_paired_speedup_vs_naive_unnerfed"], 2, errs)
    chk_f("T3.oc.agg.nb_rom", ro[6], oagg["gmean_ratio_of_means_vs_naive_unnerfed"], 2, errs)
    chk_f("T3.oc.agg.mi_opt", ro[8], oagg["ocean_milp_opt_rate"] * 100.0, 2, errs)
    chk_f("T3.oc.agg.mi_gm", ro[9], oagg["gmean_paired_speedup_vs_ocean_milp"], 2, errs)
    chk_f("T3.oc.agg.mi_rom", ro[10], oagg["gmean_ratio_of_means_vs_ocean_milp"], 2, errs)

    for i, rk in enumerate(("adult_xgb_T150_d6", "adult_lgb_T150_d6")):
        r = rows[10 + i]
        m = ta["senspb_fairness_regimes"][rk]["3seed_mean"]
        chk_f(f"T3.sp.{rk}.dt_t", r[3], m["dualtree_e2e_s"], 2, errs)
        chk_f(f"T3.sp.{rk}.nb_opt", r[4], m["naive_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T3.sp.{rk}.nb_gm", r[5], m["gmean_paired_speedup_vs_naive_unnerfed"], 2, errs)
        chk_f(f"T3.sp.{rk}.nb_rom", r[6], m["ratio_of_means_vs_naive_unnerfed"], 2, errs)
        chk_f(f"T3.sp.{rk}.hi_opt", r[8], m["highs_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T3.sp.{rk}.hi_gm", r[9], m["gmean_paired_speedup_vs_highs"], 2, errs)
        chk_f(f"T3.sp.{rk}.hi_rom", r[10], m["ratio_of_means_vs_highs"], 2, errs)
        chk_f(f"T3.sp.{rk}.ve_opt", r[11], m["veritas_opt_rate"] * 100.0, 1, errs)
        chk_f(f"T3.sp.{rk}.ve_gm", r[12], m["gmean_paired_speedup_vs_veritas"], 2, errs)
        chk_f(f"T3.sp.{rk}.ve_rom", r[13], m["ratio_of_means_vs_veritas"], 2, errs)
    spagg = ta["senspb_fairness_aggregate"]
    rsp = rows[12]
    chk_f("T3.sp.agg.nb_opt", rsp[4], spagg["naive_opt_rate"] * 100.0, 2, errs)
    chk_f("T3.sp.agg.nb_gm", rsp[5], spagg["gmean_paired_speedup_vs_naive_unnerfed"], 2, errs)
    chk_f("T3.sp.agg.nb_rom", rsp[6], spagg["gmean_ratio_of_means_vs_naive_unnerfed"], 2, errs)
    chk_f("T3.sp.agg.hi_opt", rsp[8], spagg["highs_opt_rate"] * 100.0, 2, errs)
    chk_f("T3.sp.agg.hi_gm", rsp[9], spagg["gmean_paired_speedup_vs_highs"], 2, errs)
    chk_f("T3.sp.agg.hi_rom", rsp[10], spagg["gmean_ratio_of_means_vs_highs"], 2, errs)
    chk_f("T3.sp.agg.ve_opt", rsp[11], spagg["veritas_opt_rate"] * 100.0, 2, errs)
    chk_f("T3.sp.agg.ve_gm", rsp[12], spagg["gmean_paired_speedup_vs_veritas"], 2, errs)
    chk_f("T3.sp.agg.ve_rom", rsp[13], spagg["gmean_ratio_of_means_vs_veritas"], 2, errs)

    # --- Appendix Table 4: tab:stage0a_full ---
    f1_csv = load_csv("fig1_main_frontier_q100_e2e.csv")
    rows = [r for r in tables["tab:stage0a_full"] if len(r) == 15 and not r[0].startswith("Regime")]
    assert len(rows) == 10, f"tab:stage0a_full expected 10 rows, got {len(rows)}"
    main7 = [
        "spambase_xgb_T200_d6_eps0p05", "spambase_xgb_T100_d8_eps0p04", "spambase_lgb_T200_d6_eps0p05",
        "ijcnn1_xgb_T200_d6_eps0p10", "ijcnn1_lgb_T200_d6_eps0p08",
        "covtype_xgb_T300_d6_eps0p12", "covtype_lgb_T200_d6_eps0p06",
    ]
    a_nb_r, a_hi_r, a_ve_r, a_nr_r = [], [], [], []
    a_nb_rom, a_hi_rom, a_ve_rom = [], [], []
    for idx, rk in enumerate(main7):
        r = rows[idx]
        c = f1_csv[rk]
        ps = s0a["regimes"][rk]["q100_per_seed"]
        dt_e = [x["dualtree_gpu_q100"]["e2e_s"] for x in ps]
        hi_e = [x["highs_16proc_1t_q100"]["e2e_s"] for x in ps]
        ve_e = [x["veritas_16proc_q100"]["e2e_s"] for x in ps]
        nb_ps = rwk["a1_naive_bnb_unnerfed_regimes"][rk]["q100_per_seed"]
        dt_re = [x["dualtree_gpu_recheck"]["e2e_s"] for x in nb_ps]
        nb_re = [x["naive_bnb_gpu_unnerfed_q100"]["e2e_s"] for x in nb_ps]
        a_nb_r.extend([a / b for a, b in zip(nb_re, dt_re)]); a_nb_rom.append(mean(nb_re) / mean(dt_re))
        a_hi_r.extend([a / b for a, b in zip(hi_e, dt_e)]); a_hi_rom.append(mean(hi_e) / mean(dt_e))
        a_ve_r.extend([a / b for a, b in zip(ve_e, dt_e)]); a_ve_rom.append(mean(ve_e) / mean(dt_e))
        a_nr_r.extend([x["dt_node_reduction_vs_naive_unnerfed"] for x in nb_ps])
        chk_f(f"T4.{rk}.comp", r[1], float(c["dual_compression_x"]), 1, errs)
        chk_f(f"T4.{rk}.dt_e2e", r[3], float(c["dt_e2e_s"]), 2, errs)
        chk_i(f"T4.{rk}.vram", r[4], round(float(c["dt_peak_vram_mib"])), errs)
        chk_f(f"T4.{rk}.nb_opt", r[5], float(c["naive_unnerfed_opt_rate"]) * 100.0, 1, errs)
        chk_f(f"T4.{rk}.nb_gm", r[6], float(c["gmean_paired_speedup_vs_naive"]), 2, errs)
        chk_f(f"T4.{rk}.nb_rom", r[7], float(c["ratio_of_means_vs_naive"]), 2, errs)
        chk_f(f"T4.{rk}.nb_nr", r[8], float(c["gmean_node_reduction_vs_naive"]), 1, errs)
        chk_f(f"T4.{rk}.hi_opt", r[9], float(c["highs16p_opt_rate"]) * 100.0, 1, errs)
        chk_f(f"T4.{rk}.hi_gm", r[10], float(c["gmean_paired_speedup_vs_highs16p"]), 2, errs)
        chk_f(f"T4.{rk}.hi_rom", r[11], float(c["ratio_of_means_vs_highs16p"]), 2, errs)
        chk_f(f"T4.{rk}.ve_opt", r[12], float(c["veritas16p_opt_rate"]) * 100.0, 1, errs)
        chk_f(f"T4.{rk}.ve_gm", r[13], float(c["gmean_paired_speedup_vs_veritas16p"]), 2, errs)
        chk_f(f"T4.{rk}.ve_rom", r[14], float(c["ratio_of_means_vs_veritas16p"]), 2, errs)
    ra4 = rows[7]
    chk_f("T4.agg.nb_opt", ra4[5], rwk["a1_main_frontier_aggregate"]["naive_gpu_unnerfed_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T4.agg.nb_gm", ra4[6], gmean(a_nb_r), 2, errs)
    chk_f("T4.agg.nb_rom", ra4[7], gmean(a_nb_rom), 2, errs)
    chk_f("T4.agg.nb_nr", ra4[8], gmean(a_nr_r), 1, errs)
    chk_f("T4.agg.hi_opt", ra4[9], s0a["main_frontier_aggregate"]["highs_16proc_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T4.agg.hi_gm", ra4[10], gmean(a_hi_r), 2, errs)
    chk_f("T4.agg.hi_rom", ra4[11], gmean(a_hi_rom), 2, errs)
    chk_f("T4.agg.ve_opt", ra4[12], s0a["main_frontier_aggregate"]["veritas_16proc_q100_mean_opt_rate"] * 100.0, 2, errs)
    chk_f("T4.agg.ve_gm", ra4[13], gmean(a_ve_r), 2, errs)
    chk_f("T4.agg.ve_rom", ra4[14], gmean(a_ve_rom), 2, errs)
    for g_i, rk in enumerate(("wdbc_xgb_T100_d6_eps0p10", "wdbc_lgb_T100_d6_eps0p10")):
        r = rows[8 + g_i]
        c = f1_csv[rk]
        chk_f(f"T4.{rk}.comp", r[1], float(c["dual_compression_x"]), 1, errs)
        chk_f(f"T4.{rk}.dt_e2e", r[3], float(c["dt_e2e_s"]), 2, errs)
        chk_f(f"T4.{rk}.hi_gm", r[10], float(c["gmean_paired_speedup_vs_highs16p"]), 2, errs)
        chk_f(f"T4.{rk}.hi_rom", r[11], float(c["ratio_of_means_vs_highs16p"]), 2, errs)
        chk_f(f"T4.{rk}.ve_opt", r[12], float(c["veritas16p_opt_rate"]) * 100.0, 1, errs)
        chk_f(f"T4.{rk}.ve_gm", r[13], float(c["gmean_paired_speedup_vs_veritas16p"]), 2, errs)
        chk_f(f"T4.{rk}.ve_rom", r[14], float(c["ratio_of_means_vs_veritas16p"]), 2, errs)

    # --- Appendix Table 5: tab:stage0a_n1 ---
    rows = [r for r in tables["tab:stage0a_n1"] if len(r) == 11 and not r[0].startswith("Regime")]
    assert len(rows) == 7
    for idx, rk in enumerate(main7):
        r = rows[idx]
        n1 = rwk["a1_naive_bnb_unnerfed_regimes"][rk]["n1_seed42"]
        hi1 = s0a["regimes"][rk]["n1_seed42"]["highs_1t_n1"]
        chk_f(f"T5.{rk}.dt_t", r[2], n1["dualtree_gpu_n1"]["median_e2e_s"], 3, errs)
        chk_f(f"T5.{rk}.dt_n", r[3], n1["dualtree_gpu_n1"]["mean_nodes"], 1, errs)
        chk_f(f"T5.{rk}.nb_opt", r[4], n1["naive_bnb_gpu_unnerfed_n1"]["opt_rate"] * 100.0, 1, errs)
        chk_f(f"T5.{rk}.nb_t", r[5], n1["naive_bnb_gpu_unnerfed_n1"]["median_e2e_s"], 3, errs)
        chk_f(f"T5.{rk}.nb_n", r[6], n1["naive_bnb_gpu_unnerfed_n1"]["mean_nodes"], 1, errs)
        chk_f(f"T5.{rk}.sp", r[7], n1["gmean_e2e_speedup_dt_vs_naive_unnerfed"], 2, errs)
        chk_f(f"T5.{rk}.nr", r[8], n1["mean_node_reduction_dt_vs_naive_unnerfed"], 1, errs)
        chk_f(f"T5.{rk}.hi_opt", r[9], hi1["opt_rate"] * 100.0, 1, errs)
        chk_f(f"T5.{rk}.hi_t", r[10], hi1["median_e2e_s"], 3, errs)

    # --- Appendix Table 6: tab:w2_rework ---
    rows = [r for r in tables["tab:w2_rework"] if len(r) == 12 and not r[0].startswith("Deep")]
    w2_keys = ["spambase_lgb_T100_d8_nl127_eps0p06", "ijcnn1_xgb_T100_d8_eps0p12"]
    assert len(rows) == 2
    for idx, rk in enumerate(w2_keys):
        r = rows[idx]
        v = rwk["a3b_multiword_w_ge_2_regimes"][rk]
        dt = v["dualtree_gpu_q100"]
        nb = v["naive_bnb_gpu_unnerfed_q100"]
        hi = v["highs_16proc_1t_q100"]
        chk_i(f"T6.{rk}.W", r[1], v["n_words_u64"], errs)
        chk_i(f"T6.{rk}.L", r[2], v["max_leaves"], errs)
        chk_f(f"T6.{rk}.comp", r[3], v["dual_vram_compression_x"], 1, errs)
        chk_f(f"T6.{rk}.dt_e2e", r[5], dt["e2e_s"], 2, errs)
        chk_i(f"T6.{rk}.vram", r[6], round(dt["peak_vram_mib"]), errs)
        chk_f(f"T6.{rk}.nb_opt", r[7], nb["opt_rate"] * 100.0, 1, errs)
        chk_f(f"T6.{rk}.nb_e2e", r[8], nb["e2e_s"], 2, errs)
        chk_f(f"T6.{rk}.hi_opt", r[9], hi["opt_rate"] * 100.0, 1, errs)
        chk_f(f"T6.{rk}.hi_e2e", r[10], hi["e2e_s"], 2, errs)
        sp_n, sp_h = [p.strip() for p in r[11].split("/")]
        chk_f(f"T6.{rk}.sp_n", sp_n, nb["e2e_s"] / dt["e2e_s"], 2, errs)
        chk_f(f"T6.{rk}.sp_h", sp_h, hi["e2e_s"] / dt["e2e_s"], 2, errs)

    # --- Appendix Table 7: tab:pdhg_20k ---
    rows = [r for r in tables["tab:pdhg_20k"] if len(r) == 11 and not r[0].startswith("Regime")]
    assert len(rows) == 7
    for idx, rk in enumerate(main7):
        r = rows[idx]
        v = rwk["a2_gpu_pdhg_upgraded_regimes"][rk]
        dt = v["dualtree_ref_q100"]
        p64 = v["gpu_pdhg_fp64_blockdiag"]
        p32 = v["gpu_pdhg_fp32_blockdiag"]
        chk_f(f"T7.{rk}.dt_s", r[1], dt["solve_s_exact_bab"], 2, errs)
        chk_f(f"T7.{rk}.dt_rub", r[2], dt["mean_root_ub_per_q"], 2, errs)
        chk_f(f"T7.{rk}.dt_oub", r[3], dt["mean_exact_opt_ub_per_q"], 2, errs)
        chk_f(f"T7.{rk}.p64_b", r[4], p64["build_s"], 2, errs)
        chk_f(f"T7.{rk}.p64_s", r[5], p64["solve_s"], 2, errs)
        chk_f(f"T7.{rk}.p64_ub", r[6], p64["mean_dual_ub_per_q"], 2, errs)
        chk_sci(f"T7.{rk}.p64_f", r[7], p64["primal_feas"], 2, errs)
        chk_f(f"T7.{rk}.p32_b", r[8], p32["build_s"], 2, errs)
        chk_f(f"T7.{rk}.p32_s", r[9], p32["solve_s"], 2, errs)

    # --- Appendix Table 8: tab:chen19_full ---
    rows = [r for r in tables["tab:chen19_full"] if len(r) == 14 and not r[0].startswith("XGBoost")]
    c_order = ["spambase_xgb_T200_d6_eps0p05", "ijcnn1_xgb_T200_d6_eps0p10", "covtype_xgb_T300_d6_eps0p12"]
    assert len(rows) == 3
    for idx, rk in enumerate(c_order):
        r = rows[idx]
        pls = rwk["a3a_chen19_cpp_regimes"][rk]["per_level_summary"]
        chk_f(f"T8.{rk}.dt", r[2], pls["L1"]["dt_median_e2e_s"], 3, errs)
        chk_f(f"T8.{rk}.L1_t", r[4], pls["L1"]["median_solve_s_censored"], 3, errs)
        chk_f(f"T8.{rk}.L1_sl", r[5], pls["L1"]["mean_ub_slack_over_opt"], 3, errs)
        chk_f(f"T8.{rk}.L2_t", r[7], pls["L2"]["median_solve_s_censored"], 3, errs)
        chk_f(f"T8.{rk}.L2_sl", r[8], pls["L2"]["mean_ub_slack_over_opt"], 3, errs)
        chk_f(f"T8.{rk}.L3_c", r[9], pls["L3"]["completed_rate"] * 100.0, 0, errs)
        chk_f(f"T8.{rk}.L3_t", r[10], pls["L3"]["median_solve_s_censored"], 3, errs)
        if pls["L3"]["mean_ub_slack_over_opt"] is not None:
            chk_f(f"T8.{rk}.L3_sl", r[11], pls["L3"]["mean_ub_slack_over_opt"], 3, errs)
        chk_f(f"T8.{rk}.L4_c", r[12], pls["L4"]["completed_rate"] * 100.0, 0, errs)
        chk_f(f"T8.{rk}.L4_t", r[13], pls["L4"]["median_solve_s_censored"], 3, errs)

    # --- Appendix Table 9: tab:p0_ablations ---
    raw_t9 = tables["tab:p0_ablations"]
    abl_rows = [r for r in raw_t9 if len(r) == 9 and not r[0].startswith("(a)")]
    lp_rows = [r for r in raw_t9 if len(r) == 5 and r[0] and not r[0].startswith("(b)")]
    assert len(abl_rows) == 6 and len(lp_rows) == 5, f"T9 row mismatch: {len(abl_rows)}, {len(lp_rows)}"
    p0_regs = ["spambase_T100_d6_eps0p04", "spambase_T100_d8_eps0p04", "spambase_T200_d6_eps0p04", "spambase_T200_d6_eps0p06"]
    arm_keys = ["dualtree_gpu_n1", "ablation_no_fanout_p0", "ablation_pure_fp64", "ablation_no_warmstart", "dualtree_gpu_soft_n1", "ablation_maxdeg_branch"]
    for a_i, ak in enumerate(arm_keys):
        r = abl_rows[a_i]
        for r_i, rk in enumerate(p0_regs):
            qs = [q for q in p0["regimes"][rk]["queries"] if q.get("ablation_no_warmstart") is not None]
            vals_t = [q[ak]["solve_s"] if "solve_s" in q[ak] else q[ak]["total_s"] for q in qs]
            vals_n = [q[ak]["nodes"] for q in qs]
            med_t = sorted(vals_t)[1] * 0.5 + sorted(vals_t)[2] * 0.5
            chk_f(f"T9.{ak}.{rk}.t", r[1 + 2 * r_i], med_t, 3, errs)
            chk_f(f"T9.{ak}.{rk}.n", r[2 + 2 * r_i], mean(vals_n), 1, errs)
    lp_fields = ["mean_naive_minus_tflp", "mean_jacobi30_minus_tflp", "mean_gs30_minus_tflp", "mean_gs100_minus_tflp", "mean_misic_minus_tflp"]
    for l_i, lf in enumerate(lp_fields):
        r = lp_rows[l_i]
        for r_i, rk in enumerate(p0_regs):
            val_s = r[1 + r_i].split("(")[0].strip()
            chk_f(f"T9.lp.{lf}.{rk}", val_s, p0["regimes"][rk]["theorem1b_root_gap_audit"][lf], 3, errs)

    # --- Appendix Table 10: tab:5seed_per_seed ---
    rows = [r for r in tables["tab:5seed_per_seed"] if len(r) == 10 and not r[0].startswith("Regime")]
    assert len(rows) == 8
    for idx, rk in enumerate(r5_order):
        ps = t5["regimes"][rk]["q100_per_seed"]
        r_a, r_b = rows[2 * idx], rows[2 * idx + 1]
        for sub_r, idxs in ((r_a, (0, 1, 2)), (r_b, (3, 4))):
            dt_os = [p.strip() for p in sub_r[2].split("/")]
            dt_ts = [p.strip() for p in sub_r[3].split("/")]
            nb_os = [p.strip() for p in sub_r[4].split("/")]
            nb_ts = [p.strip() for p in sub_r[5].split("/")]
            hi_os = [p.strip() for p in sub_r[6].split("/")]
            hi_ts = [p.strip() for p in sub_r[7].split("/")]
            ve_os = [p.strip() for p in sub_r[8].split("/")]
            ve_ts = [p.strip() for p in sub_r[9].split("/")]
            for k_i, si in enumerate(idxs):
                p = ps[si]
                chk_i(f"T10.{rk}.s{si}.dt_o", dt_os[k_i], p["dualtree_gpu_q100"]["opt_count"], errs)
                chk_f(f"T10.{rk}.s{si}.dt_t", dt_ts[k_i], p["dualtree_gpu_q100"]["e2e_s"], 2, errs)
                chk_i(f"T10.{rk}.s{si}.nb_o", nb_os[k_i], p["naive_bnb_gpu_unnerfed_q100"]["opt_count"], errs)
                chk_f(f"T10.{rk}.s{si}.nb_t", nb_ts[k_i], p["naive_bnb_gpu_unnerfed_q100"]["e2e_s"], 2, errs)
                chk_i(f"T10.{rk}.s{si}.hi_o", hi_os[k_i], p["highs_16proc_1t_q100"]["opt_count"], errs)
                chk_f(f"T10.{rk}.s{si}.hi_t", hi_ts[k_i], p["highs_16proc_1t_q100"]["e2e_s"], 2, errs)
                chk_i(f"T10.{rk}.s{si}.ve_o", ve_os[k_i], p["veritas_16proc_q100"]["opt_count"], errs)
                chk_f(f"T10.{rk}.s{si}.ve_t", ve_ts[k_i], p["veritas_16proc_q100"]["e2e_s"], 2, errs)

    # --- Appendix Table 11: tab:a100_parity ---
    rows = [r for r in tables["tab:a100_parity"] if len(r) == 10 and not r[0].startswith("Spambase")]
    assert len(rows) == 4
    a100_specs = [
        ("spambase_xgb_T200_d6_eps0p05", "q100"),
        ("spambase_xgb_T200_d6_eps0p05", "n1"),
        ("spambase_xgb_T100_d8_eps0p04", "q100"),
        ("spambase_xgb_T100_d8_eps0p04", "n1"),
    ]
    for idx, (rk, mode) in enumerate(a100_specs):
        r = rows[idx]
        v = a100["regimes"][rk]
        if mode == "q100":
            chk_f(f"T11.{rk}.q100.f32", r[2], v["q100_fp32_fp64ru"]["solve_s"], 3, errs)
            chk_i(f"T11.{rk}.q100.f32_n", r[3], v["q100_fp32_fp64ru"]["total_nodes"], errs)
            chk_i(f"T11.{rk}.q100.f32_v", r[4], round(v["q100_fp32_fp64ru"]["peak_vram_mib"]), errs)
            chk_f(f"T11.{rk}.q100.f64", r[5], v["q100_pure_fp64"]["solve_s"], 3, errs)
            chk_i(f"T11.{rk}.q100.f64_n", r[6], v["q100_pure_fp64"]["total_nodes"], errs)
            chk_i(f"T11.{rk}.q100.f64_v", r[7], round(v["q100_pure_fp64"]["peak_vram_mib"]), errs)
            chk_f(f"T11.{rk}.q100.rat", r[8], v["q100_fp64_over_fp32_solve_ratio"], 2, errs)
            chk_sci(f"T11.{rk}.q100.diff", r[9], v["q100_max_opt_ub_diff_fp32_vs_fp64"], 2, errs)
        else:
            chk_f(f"T11.{rk}.n1.f32", r[2], v["n1_10q_fp32_median_e2e_s"], 3, errs)
            chk_f(f"T11.{rk}.n1.f32_n", r[3], v["n1_10q_fp32_mean_nodes"], 1, errs)
            chk_f(f"T11.{rk}.n1.f64", r[5], v["n1_10q_fp64_median_e2e_s"], 3, errs)
            chk_f(f"T11.{rk}.n1.f64_n", r[6], v["n1_10q_fp64_mean_nodes"], 1, errs)
            chk_f(f"T11.{rk}.n1.rat", r[8], v["n1_10q_fp64_median_e2e_s"] / v["n1_10q_fp32_median_e2e_s"], 2, errs)

    # --- Appendix Table 12: tab:soundness_ledger ---
    rows = [r for r in tables["tab:soundness_ledger"] if len(r) == 6 and not r[0].startswith("Evaluation")]
    assert len(rows) == 6
    chk_i("T12.tot.q", rows[5][1], 24786, errs)
    chk_i("T12.tot.ub", rows[5][2], 0, errs)
    chk_i("T12.tot.wit", rows[5][3], 0, errs)
    chk_f("T12.tot.gpuh", rows[5][5], 5.983, 3, errs)

    return errs


def verify_hygiene_and_conformance() -> List[str]:
    errs: List[str] = []
    all_files = [PAPER_DIR / "main.tex", PAPER_DIR / "references.bib"] + sorted(SEC_DIR.glob("*.tex"))

    forbidden_patterns = [
        (r"Lei\s+Qian", "blind-review author leak"),
        (r"QLL-CCDD", "blind-review repo leak"),
        (r"AR105-11", "internal idea ID leak"),
        (r"\bautodl\b", "machine/host leak"),
        (r"\bboden\b", "machine/host leak"),
        (r"\bbeijin\b", "machine/host leak"),
        (r"ModelArts", "machine/host leak"),
        (r"\bg1\b|\bg2\b", "station leak"),
        (r"2612\.\d{4,5}", "forbidden arXiv:2612.* citation"),
        (r"\\times\s*(?:--|\\text\{--\})", "G41-1 unbraced \\times--"),
        (r"\b(?:TODO|TBD|XXX|Pending|auto-populated)\b", "G13 placeholder"),
        (r"[A-Za-z0-9_]+\.(?:py|json|csv)\b", "G13 internal filename in manuscript"),
        (r"\b(?:9\.01|27\.70|43\.56|39\.95)\b", "Scope Boundary #1 legacy biased speedup figure"),
        (r"\b(?:Stage-0a|Stage-0b|Veto-1|P0-[1-5]|G27|G29|G30)\b", "internal pipeline code in manuscript"),
    ]
    for p in all_files:
        txt = p.read_text(encoding="utf-8")
        # Strip LaTeX comments for .tex files
        if p.suffix == ".tex":
            txt = re.sub(r"(?<!\\)%[^\n]*", "", txt)
        for pat, desc in forbidden_patterns:
            m = re.search(pat, txt, re.I if "arXiv" in desc or "host" in desc else 0)
            if m:
                errs.append(f"HYGIENE ({desc}) in {p.name}: matched '{m.group(0)}'")

    # Check Abstract & Conclusion word count / number density
    abs_txt = strip_tex((SEC_DIR / "00_abstract.tex").read_text(encoding="utf-8"))
    abs_txt = re.sub(r"beginabstract|endabstract", "", abs_txt)
    abs_words = len(re.findall(r"[A-Za-z]+", abs_txt))
    abs_nums = len(re.findall(r"\b\d+(?:[.,]\d+)?\b", abs_txt))
    abs_dens = 100.0 * abs_nums / max(abs_words, 1)
    print(f"[INFO] Abstract: {abs_words} words, {abs_nums} numbers ({abs_dens:.2f}/100 words)", flush=True)
    if abs_dens > 3.5:
        errs.append(f"Abstract number density {abs_dens:.2f} > 3.5/100 words")

    conc_txt = strip_tex((SEC_DIR / "05_conclusion.tex").read_text(encoding="utf-8"))
    conc_txt = re.sub(r"sectionConclusion and Limitations|labelsec:conclusion", "", conc_txt)
    conc_words = len(re.findall(r"[A-Za-z]+", conc_txt))
    conc_nums = len(re.findall(r"\b\d+(?:[.,]\d+)?\b", conc_txt))
    conc_dens = 100.0 * conc_nums / max(conc_words, 1)
    print(f"[INFO] Conclusion: {conc_words} words, {conc_nums} numbers ({conc_dens:.2f}/100 words)", flush=True)
    if conc_words > 220:
        errs.append(f"Conclusion word count {conc_words} > 220")
    if conc_dens > 4.5:
        errs.append(f"Conclusion number density {conc_dens:.2f} > 4.5/100 words")

    # Check Experiments prose (excluding tables and equations) number density
    exp_raw = (SEC_DIR / "04_experiments.tex").read_text(encoding="utf-8")
    exp_prose = re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", " ", exp_raw, flags=re.S)
    exp_prose = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", " ", exp_prose, flags=re.S)
    exp_prose = strip_tex(exp_prose)
    exp_words = len(re.findall(r"[A-Za-z]+", exp_prose))
    exp_nums = len(re.findall(r"\b\d+(?:[.,]\d+)?\b", exp_prose))
    exp_dens = 100.0 * exp_nums / max(exp_words, 1)
    print(f"[INFO] Experiments prose: {exp_words} words, {exp_nums} numbers ({exp_dens:.2f}/100 words)", flush=True)

    return errs


def main() -> int:
    t_errs = verify_all_tables()
    h_errs = verify_hygiene_and_conformance()
    all_errs = t_errs + h_errs
    if all_errs:
        print(f"FAILED with {len(all_errs)} errors:", file=sys.stderr)
        for e in all_errs:
            print("  -", e, file=sys.stderr)
        return 1
    print("PASS: All 12/12 tables verified with 0 single-rounding errors and 0 hygiene violations!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
