#!/usr/bin/env python3
"""Automated Forensic Full-Table Cell-by-Cell & Hygiene Audit (G41-3 Compliant).

Parses EVERY \\begin{tabular}...\\end{tabular} table in manuscript_icml2027_position/main.tex
and verifies every numeric cell by SINGLE rounding directly from the raw floats in:
  - results/position_gateP1_unified_audit.json
  - results/position_gateP2_confounder_free_ppi.json
Zero double-rounding, zero bare \\times\\text{--}, zero placeholders, zero RoboDojo, zero ICML-2026 leakage.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kendalltau, pearsonr

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TEX = ROOT / "manuscript_icml2027_position" / "main.tex"


def _strip_tex(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\\(?:textbf|emph|texttt|mathbf|mathrm)\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\times", "x").replace("\\text{--}", "--").replace("\\%", "%")
    s = s.replace("{", "").replace("}", "").replace("\\,", " ").strip()
    return re.sub(r"\s+", " ", s)


def _extract_table_by_label(tex: str, label: str) -> list[list[str]]:
    # Locate table environment containing \label{label}
    pattern = re.compile(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", re.DOTALL)
    for m in pattern.finditer(tex):
        blk = m.group(0)
        if f"\\label{{{label}}}" in blk:
            tb = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", blk, re.DOTALL)
            assert tb is not None, f"No tabular found in {label}"
            body = tb.group(1)
            rows: list[list[str]] = []
            for raw_line in body.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("%"):
                    continue
                if any(line.startswith(cmd) for cmd in ("\\toprule", "\\midrule", "\\bottomrule")):
                    continue
                if "&" not in line:
                    continue
                line = re.sub(r"\\\\\s*$", "", line)
                cells = [_strip_tex(c) for c in line.split("&")]
                rows.append(cells)
            return rows[1:]  # skip header row
    raise AssertionError(f"Table label {label!r} not found in main.tex")


def _fmt_signed3(x: float) -> str:
    return f"{x:+.3f}"


def _fmt_compact2(x: float) -> str:
    s = f"{x:.2f}"
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def _fmt_compact3(x: float) -> str:
    s = f"{x:.3f}"
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def _fmt_signed_compact3(x: float) -> str:
    s = f"{x:+.3f}"
    if s.startswith("+0."):
        return "+" + s[2:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def _verdict_short(v: str) -> str:
    if v == "GENUINE_PROXY_FAILURE":
        return "FAIL"
    if v == "ABOVE_ORACLE_CI95":
        return "ABV"
    return "ENV"


def main() -> None:
    tex = TEX.read_text(encoding="utf-8")
    p1 = json.loads((RES / "position_gateP1_unified_audit.json").read_text(encoding="utf-8"))
    p2 = json.loads((RES / "position_gateP2_confounder_free_ppi.json").read_text(encoding="utf-8"))

    # 1. Hygiene & G41-1 / G38 / G39 / G13 checks
    assert "RoboDojo" not in tex and "robodojo" not in tex.lower(), "FORBIDDEN: RoboDojo found in main.tex!"
    assert "icml2026" not in tex.lower() and "ICML 2026" not in tex, "FORBIDDEN: ICML 2026 found in main.tex!"
    assert "Impact Statement" in tex, "MISSING: mandatory Impact Statement section!"
    assert "not a double-counting artifact" not in tex, "FORBIDDEN G39 phrasing found!"
    assert "exact half-step" not in tex.lower(), "FORBIDDEN P1-3 phrasing found!"
    assert "WorldEval Task" not in tex, "FORBIDDEN P0-2/G38 unattributed WorldEval Task collapse phrasing!"
    bare_times = re.findall(r"(?<!\{)\\times\s*(?:\\text\{--\}|--|/)", tex)
    assert not bare_times, f"G41-1 bare \\times-- or \\times/ found: {bare_times}"
    assert "B{\\approx}0" not in tex and "B \\approx 0" not in tex, "FORBIDDEN: unverified B~0 claim!"
    assert "0.184" not in tex, "FORBIDDEN: stale Can rho_twin 0.184 (should be 0.183)!"
    placeholders = re.findall(r"\b(?:TODO|TBD|FIXME|Pending|BENCH-01|BENCH-04|P113|P133|P105|P69)\b", tex)
    assert not placeholders, f"Forbidden internal/placeholder tokens found: {placeholders}"
    raw_labels = re.findall(r"\\texttt\{(?:tab|fig|app|sec|eq):[^}]+\}", tex)
    assert not raw_labels, f"Raw LaTeX labels printed in texttt: {raw_labels}"
    assert p2["meta"].get("env_salted_independent_noise_rng") is True
    assert p2["meta"].get("two_sample_finite_Nu_prepivoted") is True
    assert p2["meta"].get("twin_positive_control_included") is True
    assert p2["meta"].get("top12_selection_primary") == "real_target_gt"
    assert p1["meta"].get("worldarena2_cross_platform_excluded_from_primary_pool") is True
    assert p1["meta"].get("ctrlworld_sr_if_merged_into_single_unit_G39") is True

    n_cells_verified = 0

    # 2. Table 1 (tab:four_prior) cell-by-cell (12 primary, 24 all, M_ind=7 across ALL 4 priors!)
    t1 = _extract_table_by_label(tex, "tab:four_prior")
    assert len(t1) == 4, f"Expected 4 rows in tab:four_prior, got {len(t1)}"
    priors = ["plugin", "jeffreys_continuous", "louis_ensemble_eb", "eb_postmean_overshrunk_lb"]
    g39 = p1["independent_real_unit_summary_G39"]
    m_ind = g39["M_ind"]
    assert m_ind == 7, f"Expected M_ind=7, got {m_ind}"
    for row, pk in zip(t1, priors):
        exp_p = f"{p1['deattenuation_summary_primary_panels'][pk]['verdicts_calibrated_alpha025']['GENUINE_PROXY_FAILURE']} / 12"
        exp_a = f"{p1['deattenuation_summary_all_24_panels'][pk]['verdicts_calibrated_alpha025']['GENUINE_PROXY_FAILURE']} / 24"
        assert row[1] == exp_p, f"Table 1 {pk} primary mismatch: {row[1]} != {exp_p}"
        assert row[2] == exp_a, f"Table 1 {pk} all24 mismatch: {row[2]} != {exp_a}"
        exp_m = f"{g39['units_rejecting_null_by_prior'][pk]} / {m_ind}"
        assert exp_m in row[3], f"Table 1 {pk} M_ind mismatch: {row[3]} missing {exp_m}"
        n_cells_verified += 3
    assert f"{g39['units_rejecting_null_conservative_Nu_eq_n']}/{m_ind}" in t1[2][3]
    n_cells_verified += 1

    # 3. Appendix Table 4 (tab:all24) — all 24 rows x 10 cells + EXACT IFF assertion (tau < ci_lo <=> FAIL)
    t4 = _extract_table_by_label(tex, "tab:all24")
    assert len(t4) == len(p1["panels"]) == 24, f"Expected 24 rows in tab:all24, got {len(t4)}"
    for idx, (row, pan) in enumerate(zip(t4, p1["panels"]), start=1):
        obs = pan["observed"]
        eb = pan["oracle_null_louis_eb"]
        pl = pan["oracle_null_plugin"]
        assert int(row[0]) == idx
        assert row[2] == ("P" if pan["is_primary_unit"] else "S"), f"Row {idx} tier mismatch"
        assert row[3] == f"{pan['n_real_trials']}/{pan['n_proxy_trials']}", f"Row {idx} n/Nu mismatch: {row[3]}"
        assert row[4] == _fmt_signed3(obs["tau"]), f"Row {idx} tau mismatch: {row[4]} vs {_fmt_signed3(obs['tau'])}"
        assert row[5] == _fmt_signed3(obs["pearson_r"]), f"Row {idx} r mismatch: {row[5]} vs {_fmt_signed3(obs['pearson_r'])}"
        assert row[6] == f"{obs['top1_regret_pp']:.1f}", f"Row {idx} top1 mismatch"
        exp_ci = f"[{eb['tau_oracle_ci95'][0]:+.3f},{eb['tau_oracle_ci95'][1]:+.3f}]"
        assert row[7] == exp_ci, f"Row {idx} CI mismatch: {row[7]} vs {exp_ci}"
        assert row[8] == f"{eb['p_deatt_one_sided']:.4f}", f"Row {idx} p_cal mismatch: {row[8]} vs {eb['p_deatt_one_sided']:.4f}"
        assert row[9] == _verdict_short(eb["verdict"]), f"Row {idx} eb verdict mismatch: {row[9]}"
        assert row[10] == _verdict_short(pl["verdict"]), f"Row {idx} plugin verdict mismatch: {row[10]}"
        # Exact IFF algebraic invariant: (obs_tau < ci_lo) <=> FAIL (zero Row-#30 contradictions!)
        is_fail = eb["verdict"] == "GENUINE_PROXY_FAILURE"
        assert is_fail == (obs["tau"] < eb["tau_oracle_ci95"][0] - 1e-9), (
            f"Row {idx} IFF violation: tau={obs['tau']} vs ci_lo={eb['tau_oracle_ci95'][0]} verdict={eb['verdict']}"
        )
        n_cells_verified += 10

    # 3b. Appendix Table (tab:h0_rank) — all 24 rows x 9 cells + EXACT H0_rank IFF assertion!
    th0 = _extract_table_by_label(tex, "tab:h0_rank")
    assert len(th0) == len(p1["panels"]) == 24, f"Expected 24 rows in tab:h0_rank, got {len(th0)}"
    for idx, (row, pan) in enumerate(zip(th0, p1["panels"]), start=1):
        obs = pan["observed"]
        eb = pan["oracle_null_louis_eb"]
        rk = pan["oracle_null_rank_preserving_h0"]
        assert int(row[0]) == idx
        assert row[2] == ("P" if pan["is_primary_unit"] else "S"), f"H0_rank row {idx} tier"
        assert row[3] == _fmt_signed3(obs["tau"]), f"H0_rank row {idx} tau: {row[3]}"
        assert row[4] == f"{rk['iso_rmse_pp']:.1f}", f"H0_rank row {idx} rmse: {row[4]} vs {rk['iso_rmse_pp']:.1f}"
        assert row[5] == _fmt_signed3(rk["iso_r2"]), f"H0_rank row {idx} r2: {row[5]} vs {_fmt_signed3(rk['iso_r2'])}"
        assert row[6] == _verdict_short(eb["verdict"]), f"H0_rank row {idx} eq verdict: {row[6]}"
        exp_rci = f"[{rk['tau_rank_null_ci95'][0]:+.3f},{rk['tau_rank_null_ci95'][1]:+.3f}]"
        assert row[7] == exp_rci, f"H0_rank row {idx} CI: {row[7]} vs {exp_rci}"
        assert row[8] == f"{rk['p_rank_one_sided']:.4f}", f"H0_rank row {idx} p: {row[8]}"
        assert row[9] == _verdict_short(rk["verdict"]), f"H0_rank row {idx} verdict: {row[9]}"
        is_rk_fail = rk["verdict"] == "GENUINE_PROXY_FAILURE"
        assert is_rk_fail == (obs["tau"] < rk["tau_rank_null_ci95"][0] - 1e-9), (
            f"H0_rank row {idx} IFF violation: tau={obs['tau']} vs ci_lo={rk['tau_rank_null_ci95'][0]} verdict={rk['verdict']}"
        )
        n_cells_verified += 9

    # 4. Excluded WorldEval-FID teaching table (tab:worldeval_fid) — 6 rows
    tfid = _extract_table_by_label(tex, "tab:worldeval_fid")
    fid_panels = p1["worldeval_fid_prop31_pedagogical_case"]["panels"]
    assert len(tfid) == len(fid_panels) == 6
    for idx, (row, pan) in enumerate(zip(tfid, fid_panels), start=1):
        obs = pan["observed"]
        eb = pan["oracle_null_louis_eb"]
        assert int(row[1]) == pan["k_items"], f"FID row {idx} K: {row[1]}"
        assert row[2] == _fmt_signed3(obs["tau"]), f"FID row {idx} tau: {row[2]} vs {_fmt_signed3(obs['tau'])}"
        assert row[3] == _fmt_signed3(obs["pearson_r"]), f"FID row {idx} r: {row[3]} vs {_fmt_signed3(obs['pearson_r'])}"
        assert row[4] == f"{obs['top1_regret_pp']:.1f}", f"FID row {idx} top1: {row[4]}"
        assert row[5] == f"[{eb['tau_oracle_ci95'][0]:+.3f},{eb['tau_oracle_ci95'][1]:+.3f}]", f"FID row {idx} ci: {row[5]}"
        assert row[6] == f"{eb['p_deatt_one_sided']:.4f}", f"FID row {idx} p: {row[6]}"
        assert row[7] == _verdict_short(eb["verdict"]), f"FID row {idx} v: {row[7]}"
        n_cells_verified += 7

    # 5. Appendix Table 5 (tab:stress_full) — all 18 rows (15 proxy + 3 twin) x 11 cells
    t5 = _extract_table_by_label(tex, "tab:stress_full")
    assert len(t5) == 18, f"Expected 18 rows in tab:stress_full, got {len(t5)}"
    proxy_order = [
        ("NominalPhys", "exact_phys_matched"),
        ("NaiveSim", "naive_forgiving_sim"),
        ("ObsPert", "micropert_obs_only"),
        ("ActPert", "micropert_act"),
        ("Obs+Act", "micropert_obs_act"),
        ("RealTwin", "real_target_twin"),
    ]
    r_idx = 0
    for tk in ["square", "can", "lift"]:
        td = p2["tasks"][tk]
        for disp_p, pk in proxy_order:
            row = t5[r_idx]
            r_idx += 1
            assert row[0].lower() == tk and disp_p in row[1], f"Row {r_idx} label mismatch: {row[:2]}"
            m24 = td["metrics_full24"][pk]
            m12 = td["metrics_top12"][pk]
            eb = m24["oracle_null_n_paired_louis_eb"]
            assert row[2] == _fmt_signed_compact3(m24["tau"]), f"{tk}/{pk} tau24: {row[2]}"
            assert row[3] == _fmt_signed_compact3(m24["r"]), f"{tk}/{pk} r24: {row[3]}"
            assert row[4] == f"{m24['mmrv_pp']:.2f}", f"{tk}/{pk} mmrv: {row[4]}"
            assert row[5] == f"{m24['top1_regret_pp']:.2f}", f"{tk}/{pk} top1: {row[5]}"
            assert row[6] == _fmt_signed_compact3(m12["tau"]), f"{tk}/{pk} tau12: {row[6]}"
            assert row[7] == _fmt_signed_compact3(m12["r"]), f"{tk}/{pk} r12: {row[7]}"
            assert row[8] == _verdict_short(eb["verdict"]), f"{tk}/{pk} @128: {row[8]}"
            d10 = m24["true_subsample_power_n10_louis_eb"]["detection_power_pct"]
            d20 = m24["true_subsample_power_n20_louis_eb"]["detection_power_pct"]
            d40 = m24["true_subsample_power_n40_louis_eb"]["detection_power_pct"]
            assert row[9] == f"{d10:.1f} / {d20:.1f} / {d40:.1f}", f"{tk}/{pk} det: {row[9]}"
            p100 = td["ppi_phase_boundary"][pk]["J1.00_OracleJudge"]["aggregate_nondegenerate"]["n=20"]
            p078 = td["ppi_phase_boundary"][pk]["J0.78_WorldGymGPT4o"]["aggregate_nondegenerate"]["n=20"]
            p050 = td["ppi_phase_boundary"][pk]["J0.50_NoisyVLM"]["aggregate_nondegenerate"]["n=20"]
            assert row[10] == _fmt_compact3(p100["mean_trial_rho"]), f"{tk}/{pk} rho: {row[10]} vs {_fmt_compact3(p100['mean_trial_rho'])}"
            exp_j1 = f"{_fmt_compact2(p100['median_emp_mse_ess_ppi1'])}x/{_fmt_compact2(p100['median_emp_mse_ess_ppipp'])}x"
            exp_j78_50 = (
                f"{_fmt_compact2(p078['median_emp_mse_ess_ppi1'])}x/{_fmt_compact2(p078['median_emp_mse_ess_ppipp'])}x | "
                f"{_fmt_compact2(p050['median_emp_mse_ess_ppi1'])}x/{_fmt_compact2(p050['median_emp_mse_ess_ppipp'])}x"
            )
            assert row[11] == exp_j1, f"{tk}/{pk} J1 ESS: {row[11]} vs {exp_j1}"
            assert row[12] == exp_j78_50, f"{tk}/{pk} J78/50 ESS: {row[12]} vs {exp_j78_50}"
            n_cells_verified += 11

    # 6. Main Table 3 (tab:stress_compact) — single-rounded directly from raw floats!
    t3 = _extract_table_by_label(tex, "tab:stress_compact")
    assert len(t3) == 9, f"Expected 9 rows in tab:stress_compact, got {len(t3)}"
    t3_map = [
        ("square", "exact_phys_matched"),
        ("square", "micropert_obs_act"),
        ("square", "real_target_twin"),
        ("can", "micropert_act"),
        ("can", "micropert_obs_act"),
        ("lift", "naive_forgiving_sim"),
        ("lift", "micropert_act"),
    ]
    for row, (tk, pk) in zip(t3[:7], t3_map):
        m24 = p2["tasks"][tk]["metrics_full24"][pk]
        p100 = p2["tasks"][tk]["ppi_phase_boundary"][pk]["J1.00_OracleJudge"]["aggregate_nondegenerate"]["n=20"]
        exp_tr = f"{_fmt_compact2(m24['tau'])}/{_fmt_compact2(m24['r'])}"
        assert row[2] == exp_tr, f"Table 3 {tk}/{pk} tau/r single-rounding mismatch: {row[2]} vs {exp_tr}"
        assert row[3] == f"{m24['top1_regret_pp']:.1f}", f"Table 3 {tk}/{pk} top1 mismatch: {row[3]}"
        d10 = m24["true_subsample_power_n10_louis_eb"]["detection_power_pct"]
        assert f"({d10:.1f}%)" in row[4], f"Table 3 {tk}/{pk} Det@10 mismatch: {row[4]} vs {d10:.1f}%"
        assert row[5] == _fmt_compact3(p100["mean_trial_rho"]), f"Table 3 {tk}/{pk} rho mismatch: {row[5]}"
        exp_ess = f"{_fmt_compact2(p100['median_emp_mse_ess_ppi1'])}x/{_fmt_compact2(p100['median_emp_mse_ess_ppipp'])}x"
        assert row[6] == exp_ess, f"Table 3 {tk}/{pk} ESS mismatch: {row[6]} vs {exp_ess}"
        n_cells_verified += 5

    # Verify Wide-Lift rows in Table 3
    w = p2["wide_init_positive_phase"]
    w_r = float(pearsonr(w["sr_pct"]["wide_real"], w["sr_pct"]["wide_nominal_phys"])[0])
    w_t = float(kendalltau(w["sr_pct"]["wide_real"], w["sr_pct"]["wide_nominal_phys"])[0])
    w_or = w["ppi_phase_boundary"]["wide_nominal_phys"]["J1.00_OracleJudge"]["aggregate_nondegenerate"]["n=20"]
    w_vl = w["ppi_phase_boundary"]["wide_nominal_phys"]["J0.50_NoisyVLM"]["aggregate_nondegenerate"]["n=20"]
    assert t3[7][2] == f"{_fmt_compact2(w_t)}/{w_r:.2f}", f"Wide-Lift tau/r mismatch: {t3[7][2]}"
    assert t3[7][5] == _fmt_compact3(w_or["mean_trial_rho"]), f"Wide-Lift Oracle rho mismatch: {t3[7][5]}"
    assert t3[7][6] == f"{w_or['median_emp_mse_ess_ppi1']:.2f}x/{w_or['median_emp_mse_ess_ppipp']:.2f}x"
    assert t3[8][5] == _fmt_compact3(w_vl["mean_trial_rho"]), f"Wide-Lift VLM rho mismatch: {t3[8][5]}"
    assert t3[8][6] == f"{_fmt_compact2(w_vl['median_emp_mse_ess_ppi1'])}x/{w_vl['median_emp_mse_ess_ppipp']:.2f}x"
    n_cells_verified += 5

    # 7. Appendix Table 6 (tab:stress_budgets) — 3 budgets x 6 cells
    t6 = _extract_table_by_label(tex, "tab:stress_budgets")
    assert len(t6) == 3
    for row, n in zip(t6, [10, 20, 40]):
        p1s, pps, cr, cp1, cpp = [], [], [], [], []
        for tk in ["square", "can", "lift"]:
            for pk in ["exact_phys_matched", "naive_forgiving_sim", "micropert_obs_only", "micropert_act", "micropert_obs_act"]:
                for jk in ["J1.00_OracleJudge", "J0.78_WorldGymGPT4o", "J0.50_NoisyVLM"]:
                    a = p2["tasks"][tk]["ppi_phase_boundary"][pk][jk]["aggregate_nondegenerate"][f"n={n}"]
                    p1s.append(a["median_emp_mse_ess_ppi1"])
                    pps.append(a["median_emp_mse_ess_ppipp"])
                    cr.append(a["mean_coverage95_real"])
                    cp1.append(a["mean_coverage95_ppi1"])
                    cpp.append(a["mean_coverage95_ppipp"])
        assert row[1] == f"{min(p1s):.2f}x--{max(p1s):.2f}x", f"Table 6 n={n} PPI1: {row[1]}"
        assert row[2] == f"{sum(x < 1.0 for x in p1s)} / 45"
        assert row[3] == f"{min(pps):.2f}x--{max(pps):.2f}x ({np.median(pps):.2f}x)", f"Table 6 n={n} PPI++: {row[3]}"
        assert row[4] == f"{min(cr):.3f}--{max(cr):.3f}", f"Table 6 n={n} covR: {row[4]}"
        assert row[5] == f"{min(cp1):.3f}--{max(cp1):.3f}", f"Table 6 n={n} cov1: {row[5]}"
        assert row[6] == f"{min(cpp):.3f}--{max(cpp):.3f}", f"Table 6 n={n} covPP: {row[6]}"
        n_cells_verified += 6

    # 8. Appendix E Table (tab:mogstad_cs) — Check 3 Mogstad 95% Simultaneous Rank CS summary (8 rows x 5 cells)
    tmog = _extract_table_by_label(tex, "tab:mogstad_cs")
    assert len(tmog) == 8, f"Expected 8 rows in tab:mogstad_cs top tabular, got {len(tmog)}"
    m3 = p1["check3_mogstad_simultaneous_rank_cs_demo"]
    se_keys = ["Pick Coke Can (Coarse)", "Move Near (Coarse)", "Open Drawer (Contact)", "Close Drawer (Contact)", "Open Drawer + Apple (Contact-LH)"]
    for row, sk in zip(tmog[:5], se_keys):
        sd_m = m3["simplerenv_5tasks_oracle"][sk]
        assert row[2] == f"{sd_m['critical_value_max_t']:.3f}", f"Mogstad {sk} crit: {row[2]}"
        assert row[4] == f"{sd_m['n_plausible_top1']} / 6", f"Mogstad {sk} top1: {row[4]}"
        assert row[6] == f"{sd_m['mean_cs_width']:.2f}", f"Mogstad {sk} width: {row[6]}"
        n_cells_verified += 3
    wg_o = m3["worldgym_17tasks_summary"]["oracle_kappa1.00"]
    wg_g = m3["worldgym_17tasks_summary"]["gpt4o_kappa0.78"]
    cw_o = m3["ctrlworld_7tasks_oracle_summary"]
    assert tmog[5][3] == f"{wg_o['tasks_top1_uniquely_identified']} / 17" and tmog[5][5] == f"{wg_o['tasks_all_ranks_1_to_3_indistinguishable']} / 17" and tmog[5][6] == f"{wg_o['mean_cs_width']:.2f}"
    assert tmog[6][3] == f"{wg_g['tasks_top1_uniquely_identified']} / 17" and tmog[6][5] == f"{wg_g['tasks_all_ranks_1_to_3_indistinguishable']} / 17" and tmog[6][6] == f"{wg_g['mean_cs_width']:.2f}"
    assert tmog[7][3] == f"{cw_o['tasks_top1_uniquely_identified']} / 7" and tmog[7][5] == f"{cw_o['tasks_all_ranks_1_to_3_indistinguishable']} / 7" and tmog[7][6] == f"{cw_o['mean_cs_width']:.2f}"
    n_cells_verified += 9

    print(
        f"G41-3 FULL-TABLE CELL-BY-CELL AUDIT PASSED: {n_cells_verified} table cells verified with 0 DIFF "
        f"(single-rounded from raw JSON floats), 0 bare \\times--, 0 G38/G39 violations, 0 placeholders."
    )


if __name__ == "__main__":
    main()
