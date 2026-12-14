#!/usr/bin/env python3
"""Automated Forensic Number & Hygiene Audit for Merged ICML 2027 Position Paper.

Cross-checks every key reported number in manuscript_icml2027_position/main.tex
against the two verified JSON outputs:
  - results/position_gateP1_unified_audit.json
  - results/position_gateP2_confounder_free_ppi.json (v2 env-salted RNG + matched-n subsampling)
Exits non-zero if any discrepancy, forbidden token, or RoboDojo reference is found.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TEX = ROOT / "manuscript_icml2027_position" / "main.tex"


def main() -> None:
    tex = TEX.read_text(encoding="utf-8")
    p1 = json.loads((RES / "position_gateP1_unified_audit.json").read_text(encoding="utf-8"))
    p2 = json.loads((RES / "position_gateP2_confounder_free_ppi.json").read_text(encoding="utf-8"))

    # 1. Zero forbidden / placeholder / RoboDojo / legacy tokens / code enums
    assert "RoboDojo" not in tex and "robodojo" not in tex.lower(), "FORBIDDEN: RoboDojo found in main.tex!"
    assert "icml2026" not in tex.lower() and "ICML 2026" not in tex, "FORBIDDEN: ICML 2026 found in main.tex!"
    assert "Impact Statement" in tex, "MISSING: mandatory Impact Statement section!"
    placeholders = re.findall(r"\b(?:TODO|TBD|FIXME|Pending|BENCH-01|BENCH-04|P113|P133|P105|P69)\b", tex)
    assert not placeholders, f"Forbidden internal/placeholder tokens found: {placeholders}"
    raw_labels = re.findall(r"\\texttt\{(?:tab|fig|app|sec|eq):[^}]+\}", tex)
    assert not raw_labels, f"Raw LaTeX labels printed in texttt: {raw_labels}"
    code_enums = re.findall(r"GENUINE\\_PROXY\\_FAILURE|ATTENUATION\\_CONSISTENT|ABOVE_ORACLE", tex)
    assert not code_enums, f"Internal enum strings found in prose: {code_enums}"
    assert p2["meta"].get("env_salted_independent_noise_rng") is True, "Gate P2 JSON must be v2 env-salted!"
    assert p2["meta"].get("matched_n_subsampling_power") is True, "Gate P2 JSON must have matched-n subsampling!"

    # 2. Exact JSON-to-LaTeX numeric consistency checks
    ds = p1["deattenuation_summary_37_panels"]
    cat = p1["system_catalog"]
    th = p1["theory_verified"]
    wg = p1["worldgym_per_task_meta"]
    sq = p2["tasks"]["square"]
    cn = p2["tasks"]["can"]
    lf = p2["tasks"]["lift"]

    checks: list[tuple[str, str]] = [
        ("all37_median_tau", f"{cat['all_37_real_vs_proxy_panel_tau_distribution']['median']:+.3f}"),
        ("louis_eb_genuine_fail", f"{ds['louis_ensemble_eb']['verdicts_two_sided_ci95_lower_alpha025']['GENUINE_PROXY_FAILURE']}/37"),
        ("louis_eb_att_cons", f"{ds['louis_ensemble_eb']['verdicts_two_sided_ci95_lower_alpha025']['ATTENUATION_CONSISTENT']}/37"),
        ("louis_eb_holm025", f"{ds['louis_ensemble_eb']['holm_fwer_025_genuine_failures']} / 37"),
        ("plugin_genuine_fail", f"{ds['plugin']['verdicts_two_sided_ci95_lower_alpha025']['GENUINE_PROXY_FAILURE']} / 37"),
        ("jeffreys_genuine_fail", f"{ds['jeffreys_continuous']['verdicts_two_sided_ci95_lower_alpha025']['GENUINE_PROXY_FAILURE']} / 37"),
        ("eb_lb_genuine_fail", f"{ds['eb_postmean_overshrunk_lb']['verdicts_two_sided_ci95_lower_alpha025']['GENUINE_PROXY_FAILURE']} / 37"),
        ("worldgym_17task_tau", f"{wg['observed_mean_per_task_tau']:+.4f}"),
        ("prop1_narrow_m1", f"{th['prop1_fuzz_table'][0]['exact_asymptotic_limit']:.4f}"),
        ("prop2_oracle_n10", f"{th['prop2_judge_power_table']['Human_Oracle_J1.00']['mde_80pct_pp_by_n']['n=10']:.2f}"),
        ("prop2_gpt4o_n10", f"{th['prop2_judge_power_table']['WorldGym_GPT4o_J0.78']['mde_80pct_pp_by_n']['n=10']:.2f}"),
        ("prop2_j050_n10", f"{th['prop2_judge_power_table']['Parametric_J0.50']['mde_80pct_pp_by_n']['n=10']:.2f}"),
        ("prop2_oracle_n_for_10pp", str(th['prop2_judge_power_table']['Human_Oracle_J1.00']['n_required_for_10pp_mde_80pct'])),
        ("prop2_gpt4o_n_for_10pp", str(th['prop2_judge_power_table']['WorldGym_GPT4o_J0.78']['n_required_for_10pp_mde_80pct'])),
        ("p2_square_obs_act_r", f"{sq['metrics_full24']['micropert_obs_act']['r']:.3f}"),
        ("p2_square_exact_top1", f"{sq['metrics_full24']['exact_phys_matched']['top1_regret_pp']:.2f}"),
        ("p2_can_actpert_top1", f"{cn['metrics_full24']['micropert_act']['top1_regret_pp']:.2f}"),
        ("p2_can_actpert_mmrv", f"{cn['metrics_full24']['micropert_act']['mmrv_pp']:.2f}"),
        ("p2_can_obs_only_r", f"{cn['metrics_full24']['micropert_obs_only']['r']:.3f}"),
        ("p2_square_obs_only_rho", f"{sq['ppi_phase_boundary']['micropert_obs_only']['J1.00_OracleJudge']['aggregate_nondegenerate']['n=20']['mean_trial_rho']:.3f}"),
        ("p2_lift_actpert_rho", f"{lf['ppi_phase_boundary']['micropert_act']['J1.00_OracleJudge']['aggregate_nondegenerate']['n=20']['mean_trial_rho']:.3f}"),
    ]

    missing = [(name, tok) for name, tok in checks if tok not in tex]
    assert not missing, f"Number mismatches in main.tex: {missing}"

    print(
        f"MERGED POSITION FORENSIC AUDIT PASSED: {len(checks)}/{len(checks)} exact JSON-to-LaTeX checks verified, "
        f"0 placeholders, 0 RoboDojo, 0 ICML-2026 leakage, env-salted v2 & matched-n verified."
    )


if __name__ == "__main__":
    main()
