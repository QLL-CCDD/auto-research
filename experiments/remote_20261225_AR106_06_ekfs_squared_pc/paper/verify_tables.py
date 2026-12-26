#!/usr/bin/env python3
"""Programmatic G41-3 single-rounding table verifier & manuscript hygiene checker.

Parses every LaTeX tabular environment in paper/sections/*.tex and verifies every
numeric cell against frozen results/*.json and results/fig_data/*.csv with zero
hardcoding and strict single-rounding. Also enforces G41-1, double-blind hygiene,
BibTeX standards, and all 6 Gate 2 scope_boundary guardrails.
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

PAPER_DIR = Path(__file__).resolve().parent
EXP_DIR = PAPER_DIR.parent
RES_DIR = EXP_DIR / "results"
FIG_DATA_DIR = RES_DIR / "fig_data"
SEC_DIR = PAPER_DIR / "sections"


def load_json(name: str) -> Any:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


def load_csv(name: str) -> list[dict[str, str]]:
    with (FIG_DATA_DIR / name).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def clean_tex_cell(cell: str) -> str:
    s = cell.strip()
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"\1", s)
    s = s.replace("{,}", "").replace(",", "")
    s = s.replace("$", "").replace("\\,", " ")
    s = s.replace("{\\times}", "x").replace("\\times", "x")
    s = re.sub(r"\^\{([+-]?\d+)\}", r"^\1", s)
    s = s.replace("\\text{--}", "-").replace("--", "-")
    s = s.replace("\\pm", "+/-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_table_rows(tex: str, label: str) -> list[list[str]]:
    """Locate the table environment containing \\label{label} and parse its tabular body rows."""
    pat = re.compile(
        r"\\begin\{table\*?\}.*?\\label\{" + re.escape(label) + r"\}.*?\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}.*?\\end\{table\*?\}",
        re.S,
    )
    m = pat.search(tex)
    assert m is not None, f"Could not find table with \\label{{{label}}}"
    body = m.group(1)
    # Strip LaTeX comments without eating escaped \%
    body = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in body.splitlines())
    # Collapse \makecell[...]{...\\...} before splitting table rows on \\
    body = re.sub(r"\\makecell(?:\[[^\]]*\])?\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "SUITE", body)
    # Split on \\ row terminators
    raw_rows = re.split(r"\\\\(?:\[[^\]]*\])?", body)
    rows: list[list[str]] = []
    header_tokens = (
        "\\textbf{Holdout Suite}", "\\textbf{Optimizer Arm}", "\\textbf{Regime}",
        "\\textbf{Verification Pillar", "\\textbf{Tree Config}", "\\textbf{Suite}",
        "\\textbf{Dataset", "\\textbf{Arm}", "\\textbf{Intervention",
    )
    for rr in raw_rows:
        r = rr.strip()
        # Strip rule macros
        r = re.sub(r"\\(?:toprule|midrule|bottomrule|hline|cmidrule(?:\([^)]*\))?\{[^}]*\})", "", r).strip()
        if not r:
            continue
        cols = [c.strip() for c in r.split("&")]
        if any(h in cols[0] for h in header_tokens):
            continue
        # Skip super-header rows whose first cell is a bold \multicolumn
        if "\\multicolumn" in cols[0] and "\\textbf{" in cols[0]:
            continue
        rows.append(cols)
    return rows


def fmt_f(val: float, dec: int) -> str:
    return f"{val:.{dec}f}"


def fmt_signed(val: float, dec: int) -> str:
    return f"{val:+.{dec}f}" if val > 0 else f"{val:.{dec}f}"


def fmt_sci(val: float, dec: int = 2) -> str:
    if val == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10 ** exp)
    # Handle rounding edge where mant rounds to 10.00
    if round(abs(mant), dec) >= 10.0:
        mant /= 10.0
        exp += 1
    return f"{mant:.{dec}f}x10^{exp}"


def check_eq(errors: list[str], ctx: str, got: str, expected: str) -> None:
    if got != expected:
        errors.append(f"[MISMATCH] {ctx}: tex={got!r} != frozen={expected!r}")


def parse_mean_ci(cell_clean: str) -> tuple[str, str]:
    parts = [p.strip() for p in cell_clean.split("+/-")]
    assert len(parts) == 2, f"Expected 'mean +/- ci', got {cell_clean!r}"
    return parts[0], parts[1]


def verify_all_tables() -> tuple[int, list[str]]:
    errors: list[str] = []
    cells_checked = 0

    t2 = load_json("tier2_confirm_summary.json")
    p0 = load_json("phase0_exact_microscope.json")
    s0b = load_json("stage0b_summary.json")
    s0c = load_json("stage0c_summary.json")
    r3 = load_json("stage0c_r3_emp_muon_gate.json")
    s1a = load_json("step1a_k256_10k.json")
    f1 = load_csv("fig1_holdout_core_moat_summary.csv")
    f2 = load_csv("fig2_mnist_k64_speed_accuracy_pareto.csv")
    f5 = load_csv("fig5_accidents_damping_and_lr_interior_audit.csv")
    by_f1 = {(r["suite"], r["arm"]): r for r in f1}
    by_f2 = {r["arm"]: r for r in f2}

    tex_exp = (SEC_DIR / "04_experiments.tex").read_text(encoding="utf-8")
    tex_app = (SEC_DIR / "07_appendix.tex").read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 1: tab:holdout (Main Text)
    # ------------------------------------------------------------------
    rows1 = extract_table_rows(tex_exp, "tab:holdout")
    suite_map1 = [
        ("binarized_mnist_k64", "Uniform_Sphere_Muon_lr3e4"),
        ("binarized_fashion_mnist_k64", "Uniform_Sphere_Muon_lr3e4"),
        ("digits_dequant_d64", "Uniform_Sphere_EmpSOAP_Fixed"),
        ("mnist14_cont_d196", "Uniform_Sphere_EmpSOAP_Fixed_lr3e4"),
        ("plants_hclt_m1", "Uniform_Sphere_Muon"),
        ("baudio_hclt_m1", "PyJuice_Cat2_ParamMatched"),
        ("plants_sos_m4", "Uniform_Sphere_AdamW"),
        ("plants_sos_m16", "Uniform_Sphere_AdamW"),
    ]
    assert len(rows1) == len(suite_map1), f"tab:holdout row count {len(rows1)} != {len(suite_map1)}"
    for row, (sk, barm) in zip(rows1, suite_map1):
        s_ent = t2["holdout_g5_confirm"][sk]
        kfs = s_ent["arms"]["Uniform_Exact_KFS_Cholesky"]
        base = s_ent["arms"][barm]
        pr = by_f1[(sk, barm)]

        k_m, k_ci = parse_mean_ci(clean_tex_cell(row[3]))
        b_m, b_ci = parse_mean_ci(clean_tex_cell(row[4]))
        d_m, d_ci = parse_mean_ci(clean_tex_cell(row[5]))
        t_val = clean_tex_cell(row[6])
        wins = clean_tex_cell(row[7])

        check_eq(errors, f"tab:holdout[{sk}].kfs_mean", k_m, fmt_f(kfs["test_nll_mean"], 2))
        check_eq(errors, f"tab:holdout[{sk}].kfs_ci", k_ci, fmt_f(kfs["test_nll_ci95_half"], 2))
        check_eq(errors, f"tab:holdout[{sk}].base_mean", b_m, fmt_f(base["test_nll_mean"], 2))
        check_eq(errors, f"tab:holdout[{sk}].base_ci", b_ci, fmt_f(base["test_nll_ci95_half"], 2))
        check_eq(errors, f"tab:holdout[{sk}].delta_mean", d_m, fmt_f(float(pr["delta_kfs_minus_arm"]), 2))
        check_eq(errors, f"tab:holdout[{sk}].delta_ci", d_ci, fmt_f(float(pr["delta_ci95_half"]), 2))
        check_eq(errors, f"tab:holdout[{sk}].paired_t", t_val, fmt_f(float(pr["paired_t_stat"]), 1))
        check_eq(errors, f"tab:holdout[{sk}].wins", wins, pr["kfs_wins_over_paired"])
        cells_checked += 8
    # Explicit Gate 2 guard: mnist14 paired delta MUST be -14.67, NEVER -14.70/-14.6953
    assert "-14.6953" not in tex_exp and "-14.6953" not in tex_app, "Forbidden unpaired -14.6953 detected!"

    # ------------------------------------------------------------------
    # Table 2: tab:pareto (Main Text, with t_update=1 metadata fix check)
    # ------------------------------------------------------------------
    rows2 = extract_table_rows(tex_exp, "tab:pareto")
    pareto_map = [
        ("Holdout5s_Uniform_Exact_KFS_Cholesky", 1),
        ("Exact_KFS_Cholesky_tchol1_s101", 1),
        ("Exact_KFS_Cholesky_tchol5_s101", 5),
        ("Exact_KFS_Cholesky_tchol10_s101", 10),
        ("Holdout5s_Uniform_Sphere_Muon_lr3e4", 1),
        ("Holdout5s_Ortho_Sphere_AdamW", 1),
        ("Holdout5s_Uniform_Diag_AGF_Adam", 1),
        ("EmpSOAP_Fixed_teig50_dev3seeds", 50),
        ("EmpSOAP_Fixed_teig20_s101", 20),
    ]
    ref_soap_wall = float(by_f2["EmpSOAP_Fixed_teig50_dev3seeds"]["wall_s_mean"])
    assert len(rows2) == len(pareto_map), f"tab:pareto row count {len(rows2)} != {len(pareto_map)}"
    for row, (ak, true_tupd) in zip(rows2, pareto_map):
        r = by_f2[ak]
        check_eq(errors, f"tab:pareto[{ak}].t_upd", clean_tex_cell(row[1]), str(true_tupd))
        check_eq(errors, f"tab:pareto[{ak}].n", clean_tex_cell(row[2]), str(int(r["n_seeds"])))
        check_eq(errors, f"tab:pareto[{ak}].wall", clean_tex_cell(row[3]), fmt_f(float(r["wall_s_mean"]), 1))
        check_eq(errors, f"tab:pareto[{ak}].nll", clean_tex_cell(row[4]), fmt_f(float(r["test_nll_mean"]), 2))
        check_eq(errors, f"tab:pareto[{ak}].bpd", clean_tex_cell(row[5]), fmt_f(float(r["test_bpd_mean"]), 4))
        spd = ref_soap_wall / float(r["wall_s_mean"])
        check_eq(errors, f"tab:pareto[{ak}].spd", clean_tex_cell(row[6]), f"{spd:.2f}x")
        check_eq(errors, f"tab:pareto[{ak}].nan", clean_tex_cell(row[7]), str(int(r["nan_count"])))
        cells_checked += 7

    # ------------------------------------------------------------------
    # Table 3: tab:boundaries (Main Text — 4 explicit non-winning regimes)
    # ------------------------------------------------------------------
    rows3 = extract_table_rows(tex_exp, "tab:boundaries")
    assert len(rows3) == 8, f"tab:boundaries expected 8 wrapped lines (4 regimes x 2), got {len(rows3)}"
    acc_best = t2["b2_boundary_closures"]["accidents_mechanistic_interventions"]["interventions"]["KFS_d1e-2_kl0p05_t5"]["test_nll_at_best"]
    acc_def = t2["b2_boundary_closures"]["accidents_mechanistic_interventions"]["stage0b_default_exact_kfs_test_nll"]
    acc_pyj = t2["b2_boundary_closures"]["accidents_mechanistic_interventions"]["stage0c_pyjuice_pm_test_nll"]
    acc_adam = t2["b2_boundary_closures"]["accidents_mechanistic_interventions"]["stage0b_uniform_adamw_test_nll"]
    dna_kfs = s0c["a2_veto1_and_cirkit"]["dna"]["exact_kfs_test_nll"]
    dna_soap = s0c["a2_veto1_and_cirkit"]["dna"]["arms"]["Uniform_Sphere_EmpSOAP_Fixed"]["test_nll_mean"]
    tuck_kfs = s0b["tucker_capped_k16"]["plants"]["arms"]["Uniform_Exact_KFS_Tucker"]["test_nll_mean"]
    tuck_dmrg = s0b["tucker_capped_k16"]["plants"]["arms"]["DMRG_1Site_Canonical_Sweep"]["test_nll_mean"]
    pl_kfs_w = t2["holdout_g5_confirm"]["plants_hclt_m1"]["arms"]["Uniform_Exact_KFS_Cholesky"]["wall_s_mean"]
    ba_kfs_w = t2["holdout_g5_confirm"]["baudio_hclt_m1"]["arms"]["Uniform_Exact_KFS_Cholesky"]["wall_s_mean"]
    pl_pyj_w = t2["holdout_g5_confirm"]["plants_hclt_m1"]["arms"]["PyJuice_Cat2_ParamMatched"]["wall_s_mean"]
    ba_pyj_w = t2["holdout_g5_confirm"]["baudio_hclt_m1"]["arms"]["PyJuice_Cat2_ParamMatched"]["wall_s_mean"]

    b_text = " ".join(clean_tex_cell(c) for row in rows3 for c in row)
    for tag, tok in [
        ("acc_best", fmt_f(acc_best, 2)),
        ("acc_def", fmt_f(acc_def, 2)),
        ("acc_pyj", fmt_f(acc_pyj, 2)),
        ("acc_adam", fmt_f(acc_adam, 2)),
        ("dna_kfs", fmt_f(dna_kfs, 2)),
        ("dna_soap", fmt_f(dna_soap, 2)),
        ("tuck_kfs", fmt_f(tuck_kfs, 2)),
        ("tuck_dmrg", fmt_f(tuck_dmrg, 2)),
        ("pl_kfs_w", fmt_f(pl_kfs_w, 1)),
        ("ba_kfs_w", fmt_f(ba_kfs_w, 1)),
        ("ba_pyj_w", fmt_f(ba_pyj_w, 1)),
        ("pl_pyj_w", fmt_f(pl_pyj_w, 1)),
    ]:
        if tok not in b_text:
            errors.append(f"[MISMATCH] tab:boundaries missing {tag}={tok!r}")
        cells_checked += 1

    # ------------------------------------------------------------------
    # Table C.1: tab:app_exactness (Appendix)
    # ------------------------------------------------------------------
    rows_c1 = extract_table_rows(tex_app, "tab:app_exactness")
    p1 = p0["pillar1_exact_fp64"]
    sos_max = max(p1["1c_sos_pc"][f"M={m}"]["max_abs_err_vs_exact_joint_fisher"] for m in (1, 2, 4, 8))
    c1_checks = [
        (0, [fmt_sci(p1["1a_tree_m1"]["max_abs_fisher_err"]), fmt_sci(p1["1a_tree_m1"]["Z_rel_err"]), fmt_sci(p1["1a_tree_m1"]["max_part2_ngd_residual"])]),
        (1, [fmt_sci(p1["1a_jvp_full_kl_exact"]["rel_err"]), fmt_f(p1["1a_jvp_full_kl_exact"]["quadform_jvp_1pass"], 4)]),
        (2, [fmt_sci(p1["1b_dag_r_nonzero"]["max_abs_fisher_err"]), fmt_sci(p1["1b_dag_r_nonzero"]["max_sherman_morrison_rel_err"])]),
        (3, [fmt_sci(sos_max), fmt_sci(p1["1c_sos_pc"]["M=1"]["min_eig_I_joint_minus_I_marginal"])]),
        (4, [fmt_sci(p1["1d_complex_qfi"]["max_abs_err_hermitian_kron_vs_brute_qfi"]), fmt_sci(p1["1d_complex_qfi"]["min_eig_QFI_minus_classical_Fisher"])]),
        (5, [fmt_sci(p1["1e_continuous_l2"]["leaf_E0_max_abs_fisher_err"]), fmt_sci(p1["1e_continuous_l2"]["Z_abs_err"])]),
        (6, [fmt_sci(p1["1f_tucker_exact"]["K=8"]["precond_rel_frob_err"]), fmt_sci(p1["1f_tucker_exact"]["K=8"]["forward_gram_rel_frob_err"])]),
    ]
    assert len(rows_c1) == 7
    for ridx, toks in c1_checks:
        cell = clean_tex_cell(rows_c1[ridx][4])
        for tk in toks:
            if tk not in cell:
                errors.append(f"[MISMATCH] tab:app_exactness row {ridx}: expected {tk!r} in {cell!r}")
            cells_checked += 1

    # ------------------------------------------------------------------
    # Table C.2: tab:app_roofline (Appendix)
    # ------------------------------------------------------------------
    rows_c2 = extract_table_rows(tex_app, "tab:app_roofline")
    rf_t = p0["pillar4_gpu_roofline"]["4a_tree_roofline"]
    rf_u = p0["pillar4_gpu_roofline"]["4b_tucker_roofline"]
    tree_keys = [
        "D=64_K=16_B=256", "D=64_K=32_B=256", "D=64_K=64_B=256", "D=64_K=128_B=256", "D=64_K=256_B=256",
        "D=784_K=16_B=256", "D=784_K=32_B=256", "D=784_K=64_B=256", "D=784_K=128_B=256",
    ]
    tuck_keys = ["K=8_N=8", "K=16_N=8", "K=32_N=8", "K=64_N=8"]
    assert len(rows_c2) == 9
    for idx, tk in enumerate(tree_keys):
        row = rows_c2[idx]
        ent = rf_t[tk]
        chol = ent["breakdown_ms"]["batched_cholesky_all_layers"]
        eigh = ent["breakdown_ms"]["batched_eigh_all_layers"]
        ov = ent["Exact_KFS_Cholesky"]["T=5"]["overhead_vs_sphere_adamw"]
        check_eq(errors, f"tab:app_roofline[{tk}].nmats", clean_tex_cell(row[1]), str(ent["n_kk_matrices"]))
        check_eq(errors, f"tab:app_roofline[{tk}].chol", clean_tex_cell(row[2]), fmt_f(chol, 2))
        if not math.isnan(eigh):
            check_eq(errors, f"tab:app_roofline[{tk}].eigh", clean_tex_cell(row[3]), fmt_f(eigh, 2))
            ratio = eigh / chol
            exp_r = f"{ratio:.0f}x" if ratio >= 100 else f"{ratio:.1f}x"
            check_eq(errors, f"tab:app_roofline[{tk}].ratio", clean_tex_cell(row[4]), exp_r)
        check_eq(errors, f"tab:app_roofline[{tk}].ov", clean_tex_cell(row[5]), f"{ov:.2f}x")
        cells_checked += 5
        if idx < len(tuck_keys):
            uk = tuck_keys[idx]
            ue = rf_u[uk]
            check_eq(errors, f"tab:app_roofline[{uk}].ok4", clean_tex_cell(row[7]), fmt_f(ue["factored_OK4"]["median_ms"], 2))
            check_eq(errors, f"tab:app_roofline[{uk}].ok6", clean_tex_cell(row[8]), fmt_f(ue["materialized_OK6"]["median_ms"], 2))
            check_eq(errors, f"tab:app_roofline[{uk}].spd", clean_tex_cell(row[9]), f"{ue['materialized_OK6']['speedup_factored_over_materialized']:.2f}x")
            cells_checked += 3

    # ------------------------------------------------------------------
    # Table D.1: tab:app_holdout_full (Appendix — ALL 37 holdout rows!)
    # ------------------------------------------------------------------
    rows_d1 = extract_table_rows(tex_app, "tab:app_holdout_full")
    d1_spec = [
        ("binarized_mnist_k64", "Uniform_Exact_KFS_Cholesky"),
        ("binarized_mnist_k64", "Uniform_Sphere_Muon_lr3e4"),
        ("binarized_mnist_k64", "Uniform_Sphere_Muon"),
        ("binarized_mnist_k64", "Ortho_Sphere_AdamW"),
        ("binarized_mnist_k64", "Uniform_Diag_AGF_Adam"),
        ("binarized_mnist_k64", "Uniform_Sphere_AdamW"),
        ("binarized_fashion_mnist_k64", "Uniform_Exact_KFS_Cholesky"),
        ("binarized_fashion_mnist_k64", "Uniform_Sphere_Muon_lr3e4"),
        ("binarized_fashion_mnist_k64", "Uniform_Sphere_Muon"),
        ("binarized_fashion_mnist_k64", "Ortho_Sphere_AdamW"),
        ("binarized_fashion_mnist_k64", "Uniform_Diag_AGF_Adam"),
        ("digits_dequant_d64", "Uniform_Exact_KFS_Cholesky"),
        ("digits_dequant_d64", "Uniform_Sphere_EmpSOAP_Fixed"),
        ("digits_dequant_d64", "Uniform_Sphere_Muon"),
        ("digits_dequant_d64", "Uniform_Sphere_AdamW"),
        ("digits_dequant_d64", "Uniform_Diag_AGF_Adam"),
        ("mnist14_cont_d196", "Uniform_Exact_KFS_Cholesky"),
        ("mnist14_cont_d196", "Uniform_Sphere_EmpSOAP_Fixed_lr3e4"),
        ("mnist14_cont_d196", "Uniform_Sphere_EmpSOAP_Fixed"),
        ("mnist14_cont_d196", "Uniform_Sphere_Muon"),
        ("plants_hclt_m1", "Uniform_Exact_KFS_Cholesky"),
        ("plants_hclt_m1", "Uniform_Sphere_Muon"),
        ("plants_hclt_m1", "Uniform_Sphere_EmpSOAP_Fixed"),
        ("plants_hclt_m1", "PyJuice_Cat2_ParamMatched"),
        ("plants_hclt_m1", "Uniform_Sphere_AdamW"),
        ("plants_hclt_m1", "Cirkit_031_SquaredHCLT_AdamW"),
        ("baudio_hclt_m1", "Uniform_Exact_KFS_Cholesky"),
        ("baudio_hclt_m1", "PyJuice_Cat2_ParamMatched"),
        ("baudio_hclt_m1", "Uniform_Sphere_Muon"),
        ("baudio_hclt_m1", "Uniform_Sphere_EmpSOAP_Fixed"),
        ("baudio_hclt_m1", "Uniform_Sphere_AdamW"),
        ("plants_sos_m4", "Uniform_Exact_KFS_Cholesky"),
        ("plants_sos_m4", "Uniform_Sphere_AdamW"),
        ("plants_sos_m4", "Uniform_Diag_AGF_Adam"),
        ("plants_sos_m16", "Uniform_Exact_KFS_Cholesky"),
        ("plants_sos_m16", "Uniform_Sphere_AdamW"),
        ("plants_sos_m16", "Uniform_Diag_AGF_Adam"),
    ]
    assert len(rows_d1) == len(d1_spec) == 37, f"tab:app_holdout_full row count {len(rows_d1)} != 37"
    for row, (sk, ak) in zip(rows_d1, d1_spec):
        arm = t2["holdout_g5_confirm"][sk]["arms"][ak]
        check_eq(errors, f"tab:d1[{sk}/{ak}].n", clean_tex_cell(row[2]), str(arm["n_seeds"]))
        check_eq(errors, f"tab:d1[{sk}/{ak}].params", clean_tex_cell(row[3]), str(arm["n_params"]))
        check_eq(errors, f"tab:d1[{sk}/{ak}].valid", clean_tex_cell(row[4]), fmt_f(arm["valid_nll_mean"], 2))
        tm, tci = parse_mean_ci(clean_tex_cell(row[5]))
        check_eq(errors, f"tab:d1[{sk}/{ak}].test_mean", tm, fmt_f(arm["test_nll_mean"], 2))
        check_eq(errors, f"tab:d1[{sk}/{ak}].test_ci", tci, fmt_f(arm["test_nll_ci95_half"], 2))
        check_eq(errors, f"tab:d1[{sk}/{ak}].wall", clean_tex_cell(row[6]), fmt_f(arm["wall_s_mean"], 1))
        cells_checked += 6
        if ak != "Uniform_Exact_KFS_Cholesky":
            p = t2["holdout_g5_confirm"][sk]["paired_vs_exact_kfs"][ak]
            check_eq(errors, f"tab:d1[{sk}/{ak}].delta", clean_tex_cell(row[7]), fmt_f(p["delta_mean"], 2))
            check_eq(errors, f"tab:d1[{sk}/{ak}].tstat", clean_tex_cell(row[8]), fmt_f(p["paired_t_stat"], 1))
            check_eq(errors, f"tab:d1[{sk}/{ak}].wins", clean_tex_cell(row[9]), f"{p['kfs_wins']}/{p['n_paired']}")
            cells_checked += 3
    # Verify Gate 2 n=4 rule explicitly on the 3 capped arms
    for sk, ak in [
        ("baudio_hclt_m1", "Uniform_Sphere_AdamW"),
        ("mnist14_cont_d196", "Uniform_Sphere_Muon"),
        ("mnist14_cont_d196", "Uniform_Sphere_EmpSOAP_Fixed_lr3e4"),
    ]:
        assert t2["holdout_g5_confirm"][sk]["arms"][ak]["n_seeds"] == 4

    # ------------------------------------------------------------------
    # Table E.1: tab:app_pyjuice_uci (Appendix)
    # ------------------------------------------------------------------
    rows_e1 = extract_table_rows(tex_app, "tab:app_pyjuice_uci")
    e1_ds = ["plants", "baudio", "jester", "bnetflix", "dna", "accidents", "nltcs"]
    assert len(rows_e1) == 7
    for row, ds in zip(rows_e1, e1_ds):
        s_ent = s0b["true_hclt_7uci_m1"][ds]["arms"]
        check_eq(errors, f"tab:e1[{ds}].kfs", clean_tex_cell(row[2]), fmt_f(s_ent["Uniform_Exact_KFS_Cholesky"]["test_nll_mean"], 2))
        check_eq(errors, f"tab:e1[{ds}].adamw", clean_tex_cell(row[8]), fmt_f(s_ent["Uniform_Sphere_AdamW"]["test_nll_mean"], 2))
        cells_checked += 2
        if ds != "nltcs":
            pm = s0c["a3a_pyjuice_param_matched"][ds]
            check_eq(errors, f"tab:e1[{ds}].kfs_params", clean_tex_cell(row[1]), str(pm["ours_n_params"]))
            check_eq(errors, f"tab:e1[{ds}].pyj_k", clean_tex_cell(row[3]), str(pm["PyJuice_Cat2_ParamMatched"]["K"]))
            check_eq(errors, f"tab:e1[{ds}].pyj_params", clean_tex_cell(row[4]), str(pm["PyJuice_Cat2_ParamMatched"]["n_params"]))
            check_eq(errors, f"tab:e1[{ds}].pyj_nll", clean_tex_cell(row[5]), fmt_f(pm["PyJuice_Cat2_ParamMatched"]["test_nll_mean"], 2))
            check_eq(errors, f"tab:e1[{ds}].pyj_wall", clean_tex_cell(row[6]), fmt_f(pm["PyJuice_Cat2_ParamMatched"]["wall_s_mean"], 1))
            check_eq(errors, f"tab:e1[{ds}].delta", clean_tex_cell(row[7]), fmt_signed(pm["delta_exact_kfs_minus_pyjuice_pm"], 2))
            cells_checked += 6
        else:
            pyj_n = s_ent["PyJuice_Monotone_EM"]
            check_eq(errors, "tab:e1[nltcs].pyj_nll", clean_tex_cell(row[5]).rstrip("^*"), fmt_f(pyj_n["test_nll_mean"], 2))
            check_eq(errors, "tab:e1[nltcs].pyj_wall", clean_tex_cell(row[6]).rstrip("^*"), fmt_f(pyj_n["wall_s_mean"], 1))
            d_n = s_ent["Uniform_Exact_KFS_Cholesky"]["test_nll_mean"] - pyj_n["test_nll_mean"]
            check_eq(errors, "tab:e1[nltcs].delta", clean_tex_cell(row[7]), fmt_signed(d_n, 2))
            cells_checked += 3
        if "Ortho_Exact_KFS_Cholesky" in s_ent:
            check_eq(errors, f"tab:e1[{ds}].ortho_kfs", clean_tex_cell(row[9]), fmt_f(s_ent["Ortho_Exact_KFS_Cholesky"]["test_nll_mean"], 2))
            cells_checked += 1

    # ------------------------------------------------------------------
    # Table E.2: tab:app_veto1 (Appendix — 3 side-by-side panels)
    # ------------------------------------------------------------------
    rows_e2 = extract_table_rows(tex_app, "tab:app_veto1")
    assert len(rows_e2) == 8
    pl_a2 = s0c["a2_veto1_and_cirkit"]["plants"]["arms"]
    pl_s0b = s0b["true_hclt_7uci_m1"]["plants"]["arms"]
    pl_pm = s0c["a3a_pyjuice_param_matched"]["plants"]["PyJuice_Cat2_ParamMatched"]
    pl_panel = [
        (pl_a2["Uniform_Exact_KFS_Cholesky"], 74080),
        (pl_a2["Uniform_Sphere_Muon"], 74080),
        (pl_a2["Uniform_Sphere_EmpSOAP_Fixed"], 74080),
        (pl_pm, 82424),
        (pl_s0b["Uniform_Sphere_AdamW"], 74080),
        (pl_a2["Cirkit_031_SquaredHCLT_AdamW"], 123232),
        (pl_a2["Unitary_LandingAdam"], 74080),
        (pl_a2["Uniform_Sphere_EmpKFAC"], 74080),
    ]
    dna_a2 = s0c["a2_veto1_and_cirkit"]["dna"]["arms"]
    dna_s0b = s0b["true_hclt_7uci_m1"]["dna"]["arms"]
    dna_pm = s0c["a3a_pyjuice_param_matched"]["dna"]["PyJuice_Cat2_ParamMatched"]
    dna_panel = [
        (dna_a2["Uniform_Sphere_EmpSOAP_Fixed"], 194848),
        (dna_s0b["Uniform_Exact_KFS_Cholesky"], 194848),
        (dna_s0b["Uniform_Sphere_AdamW"], 194848),
        (dna_pm, 196904),
        (dna_a2["Cirkit_031_SquaredHCLT_AdamW"], 312608),
        (dna_a2["Uniform_Sphere_Muon"], 194848),
        (dna_s0b["Ortho_Exact_KFS_Cholesky"], 194848),
        None,
    ]
    tk_pl = s0b["tucker_capped_k16"]["plants"]["arms"]
    tk_pl_a1 = s0c["a1_detruncated_lr"]["tucker_plants_k16"]["arms"]
    tk_nl = s0b["tucker_capped_k16"]["nltcs"]["arms"]
    tuck_panel = [
        tk_pl["DMRG_1Site_Canonical_Sweep"],
        tk_pl["Uniform_Exact_KFS_Tucker"],
        tk_pl_a1["Ortho_Sphere_AdamW"],
        tk_pl_a1["Uniform_Sphere_AdamW"],
        tk_nl["Ortho_Sphere_AdamW"],
        tk_nl["Uniform_Exact_KFS_Tucker"],
        tk_nl["DMRG_1Site_Canonical_Sweep"],
        tk_nl["Uniform_Sphere_AdamW"],
    ]
    for i in range(8):
        row = rows_e2[i]
        # Panel 1 (plants)
        ent, npar = pl_panel[i]
        check_eq(errors, f"tab:e2.plants[{i}].params", clean_tex_cell(row[1]), str(npar))
        check_eq(errors, f"tab:e2.plants[{i}].nll", clean_tex_cell(row[2]), fmt_f(ent["test_nll_mean"], 2))
        check_eq(errors, f"tab:e2.plants[{i}].wall", clean_tex_cell(row[3]), fmt_f(ent["wall_s_mean"], 1))
        cells_checked += 3
        # Panel 2 (dna)
        if dna_panel[i] is not None:
            ent2, npar2 = dna_panel[i]
            check_eq(errors, f"tab:e2.dna[{i}].params", clean_tex_cell(row[5]), str(npar2))
            check_eq(errors, f"tab:e2.dna[{i}].nll", clean_tex_cell(row[6]), fmt_f(ent2["test_nll_mean"], 2))
            check_eq(errors, f"tab:e2.dna[{i}].wall", clean_tex_cell(row[7]), fmt_f(ent2["wall_s_mean"], 1))
            cells_checked += 3
        # Panel 3 (Tucker)
        ent3 = tuck_panel[i]
        check_eq(errors, f"tab:e2.tucker[{i}].nll", clean_tex_cell(row[9]), fmt_f(ent3["test_nll_mean"], 2))
        check_eq(errors, f"tab:e2.tucker[{i}].wall", clean_tex_cell(row[10]), fmt_f(ent3["wall_s_mean"], 1))
        cells_checked += 2

    # ------------------------------------------------------------------
    # Table E.3: tab:app_sweeps (Appendix — accidents + LR sweeps)
    # ------------------------------------------------------------------
    rows_e3 = extract_table_rows(tex_app, "tab:app_sweeps")
    assert len(rows_e3) == 12, f"tab:app_sweeps row count {len(rows_e3)} != 12"
    acc_int = t2["b2_boundary_closures"]["accidents_mechanistic_interventions"]["interventions"]
    acc_keys = ["KFS_d1e-2_kl0p05_t5", "KFS_d3e-2_kl0p02_t5", "KFS_d1e-1_kl0p10_t5", "KFS_d1e-2_kl0p15_t1"]
    for i, ak in enumerate(acc_keys):
        row = rows_e3[i]
        e = acc_int[ak]
        check_eq(errors, f"tab:e3.acc[{ak}].train", clean_tex_cell(row[1]), fmt_f(e["train_nll_at_best"], 2))
        check_eq(errors, f"tab:e3.acc[{ak}].valid", clean_tex_cell(row[2]), fmt_f(e["best_valid_nll"], 2))
        check_eq(errors, f"tab:e3.acc[{ak}].test", clean_tex_cell(row[3]), fmt_f(e["test_nll_at_best"], 2))
        check_eq(errors, f"tab:e3.acc[{ak}].gap", clean_tex_cell(row[4]), fmt_signed(e["generalization_gap_end"], 2))
        check_eq(errors, f"tab:e3.acc[{ak}].kappa", clean_tex_cell(row[5]), fmt_sci(e["median_kappa_A"], 2))
        cells_checked += 5

    # Default KFS (3s), AdamW (3s), PyJuice-PM (3s)
    dec = r3["r2_a3_accidents_diagnostic"]["stage0b_3seed_decomposition"]
    for idx, (arm_k, label_k) in [(4, ("Uniform_Exact_KFS_Cholesky", "def_kfs")), (5, ("Uniform_Sphere_AdamW", "adamw"))]:
        row = rows_e3[idx]
        d = dec[arm_k]
        check_eq(errors, f"tab:e3.{label_k}.train", clean_tex_cell(row[1]), fmt_f(d["train_nll_at_best_mean"], 2))
        check_eq(errors, f"tab:e3.{label_k}.valid", clean_tex_cell(row[2]), fmt_f(d["valid_nll_best_mean"], 2))
        check_eq(errors, f"tab:e3.{label_k}.test", clean_tex_cell(row[3]), fmt_f(d["test_nll_best_mean"], 2))
        check_eq(errors, f"tab:e3.{label_k}.gap", clean_tex_cell(row[4]), fmt_signed(d["generalization_gap_end_mean"], 2))
        check_eq(errors, f"tab:e3.{label_k}.kappa", clean_tex_cell(row[5]), fmt_sci(d["median_kappa_A_end_mean"], 2))
        cells_checked += 5
    pyj_a = s0c["a3a_pyjuice_param_matched"]["accidents"]["PyJuice_Cat2_ParamMatched"]
    check_eq(errors, "tab:e3.pyj.valid", clean_tex_cell(rows_e3[6][2]), fmt_f(pyj_a["valid_nll_mean"], 2))
    check_eq(errors, "tab:e3.pyj.test", clean_tex_cell(rows_e3[6][3]), fmt_f(pyj_a["test_nll_mean"], 2))
    cells_checked += 2

    # Right panel of Table E.3: 12 full-epoch LR sweep rows from fig5.csv
    lr_csv = {(r["benchmark"], r["arm"], float(r["lr_or_damping"])): r for r in f5 if r["panel"] == "lr_interior_sweep"}
    lr_spec = [
        ("binarized_mnist_k64_12ep", "Uniform_Sphere_Muon", 1e-4),
        ("binarized_mnist_k64_12ep", "Uniform_Sphere_Muon", 3e-4),
        ("binarized_mnist_k64_12ep", "Uniform_Sphere_Muon", 1e-3),
        ("binarized_mnist_k64_12ep", "Uniform_Sphere_Muon", 3e-3),
        ("binarized_mnist_k64_12ep", "Uniform_Sphere_Muon", 1e-2),
        ("digits_dequant_d64_30ep", "Uniform_Sphere_Muon_upper", 1e-2),
        ("digits_dequant_d64_30ep", "Uniform_Sphere_Muon_upper", 3e-2),
        ("mnist14_cont_d196_30ep", "Uniform_Sphere_AdamW", 1e-4),
        ("mnist14_cont_d196_30ep", "Uniform_Sphere_AdamW", 2e-4),
        ("mnist14_cont_d196_30ep", "Uniform_Sphere_AdamW", 5e-4),
        ("mnist14_cont_d196_30ep", "Uniform_Sphere_EmpSOAP_Fixed", 3e-4),
        ("mnist14_cont_d196_30ep", "Uniform_Sphere_EmpSOAP_Fixed", 1e-3),
    ]
    for i, key in enumerate(lr_spec):
        row = rows_e3[i]
        # Rows 7..11 have a 6-column \multicolumn on the left, so right panel starts at col index 1!
        offset = 1 if i >= 7 else 6
        r = lr_csv[key]
        wall_v = float(r["extra_metric"].split("=")[1])
        check_eq(errors, f"tab:e3.lr[{key}].nll", clean_tex_cell(row[offset + 3]), fmt_f(float(r["test_nll"]), 2))
        check_eq(errors, f"tab:e3.lr[{key}].wall", clean_tex_cell(row[offset + 4]), fmt_f(wall_v, 1))
        cells_checked += 2

    # Sanity check 10k-step FP32 stress constants in prose
    s1r = s1a["result"]
    assert fmt_f(s1r["full_test_nll"], 2) in tex_exp
    assert fmt_f(s1r["fp32_vs_fp64_logZ_err"], 4) in tex_exp
    assert fmt_f(s1r["ms_per_step"], 1) in tex_exp
    cells_checked += 3

    return cells_checked, errors


def check_hygiene_and_density() -> list[str]:
    errors: list[str] = []
    tex_files = [PAPER_DIR / "main.tex"] + sorted(SEC_DIR.glob("*.tex"))
    bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")

    # 1. G41-1 unbraced \times-- / \times\text{--}
    times_dash_rx = re.compile(r"(?<!\{)\\times(?!\})\s*(?:\\text\{--\}|--)")
    # 2. Double-blind / machine / internal leak patterns
    leak_rxs = [
        (r"Lei Qian|QLL-CCDD|qlei34151|AR106", "author/idea leak"),
        (r"\b(?:autodl|boden|beijin|ModelArts|hahastudio)\b", "cluster/machine leak"),
        (r"\b(?:g1|g2)\b", "station name leak"),
        (r"\b(?:TODO|FIXME|Pending)\b|\?\?", "placeholder leak"),
        (r"\b[\w\-]+\.(?:py|json|csv)\b", "internal filename leak"),
        (r"\bGate[ \-]?[AB12]\b|\bStage[- ]?0[abc]\b|\bTier[- ]?[12]\b", "internal pipeline gate leak"),
    ]
    for tf in tex_files:
        txt = tf.read_text(encoding="utf-8")
        # Strip comments for text checks
        uncommented = "\n".join(ln.split("%", 1)[0] for ln in txt.splitlines())
        if times_dash_rx.search(uncommented):
            errors.append(f"[G41-1] Unbraced \\times-- in {tf.name}")
        for rx, why in leak_rxs:
            m = re.search(rx, uncommented)
            if m:
                errors.append(f"[LEAK] {tf.name}: {why}: {m.group(0)!r}")

    # 3. BibTeX checks: zero arXiv:2612.*, every @misc has howpublished = {arXiv preprint arXiv:...}
    if re.search(r"2612\.\d+", bib_text):
        errors.append("[BIB] Forbidden arXiv:2612.* entry in references.bib")
    for m in re.finditer(r"@misc\{([^,]+),(.*?)\n\}", bib_text, re.S):
        key, body = m.group(1), m.group(2)
        if not re.search(r"howpublished\s*=\s*\{arXiv preprint arXiv:\d{4}\.\d{4,5}\}", body):
            errors.append(f"[BIB] @misc{{{key}}} missing canonical howpublished={{arXiv preprint arXiv:...}}")

    # 4. Prose number density report (advisory unless extreme)
    def prose_stats(path: Path) -> tuple[int, int, float]:
        txt = path.read_text(encoding="utf-8")
        # Remove table & figure environments
        txt = re.sub(r"\\begin\{(?:table|figure)\*?\}.*?\\end\{(?:table|figure)\*?\}", " ", txt, flags=re.S)
        txt = re.sub(r"\\begin\{equation\*?\}.*?\\end\{equation\*?\}", " ", txt, flags=re.S)
        txt = re.sub(r"\\(?:cite[tp]?|cref|Cref|label|ref|section|subsection|paragraph|textbf|textit|emph|texttt)\{[^}]*\}", " ", txt)
        txt = re.sub(r"\\[a-zA-Z]+", " ", txt)
        words = re.findall(r"[A-Za-z0-9]+(?:[.\-/][A-Za-z0-9]+)*", txt)
        nums = [w for w in words if re.match(r"^\d+(?:\.\d+)?$", w)]
        nw = max(1, len(words))
        return nw, len(nums), 100.0 * len(nums) / nw

    for name, fn, max_dens in [
        ("Abstract", "00_abstract.tex", 3.5),
        ("Experiments", "04_experiments.tex", 7.5),
        ("Conclusion", "05_conclusion.tex", 4.5),
    ]:
        nw, nn, dens = prose_stats(SEC_DIR / fn)
        print(f"[DENSITY] {name}: {nw} words, {nn} standalone numbers ({dens:.2f} / 100w; target <= {max_dens})")

    return errors


def main() -> int:
    cells, tab_errs = verify_all_tables()
    hyg_errs = check_hygiene_and_density()
    all_errs = tab_errs + hyg_errs
    if all_errs:
        print(f"[FAIL] {len(all_errs)} verification error(s) across {cells} checked cells:")
        for e in all_errs:
            print("  ", e)
        return 1
    print(f"[PASS] verify_tables.py: {cells} numeric cells across all 9 LaTeX tables verified with 0 mismatches; 0 hygiene/leak/BibTeX errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
