#!/usr/bin/env python3
"""Automated Red-Team Forensic Number Audit for BD-03 ICML 2027 Position Paper.

Cross-checks every key reported number in manuscript_icml2027_position/main.tex against the
4 programmatic JSON outputs:
  - results/forensic_18paper_tex_audit.json
  - results/theory_propositions_verified.json
  - results/real_robot_4dataset_audit.json
  - results/panda_7dof_3d_mujoco_5seed.json
Exits non-zero if any discrepancy, leftover placeholder, or forbidden benchmark token is detected.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TEX = ROOT / "manuscript_icml2027_position" / "main.tex"


def main() -> int:
    tex = TEX.read_text(encoding="utf-8")
    au = json.loads((RES / "forensic_18paper_tex_audit.json").read_text(encoding="utf-8"))
    th = json.loads((RES / "theory_propositions_verified.json").read_text(encoding="utf-8"))
    rr = json.loads((RES / "real_robot_4dataset_audit.json").read_text(encoding="utf-8"))
    pd_res = json.loads((RES / "panda_7dof_3d_mujoco_5seed.json").read_text(encoding="utf-8"))

    # 1. Zero leftover placeholders or banned tokens
    placeholders = re.findall(r"(?:TODO|TBD|FIXME|PLACEHOLDER|XXX)[A-Z0-9_]*", tex)
    assert not placeholders, f"Unresolved placeholders in main.tex: {placeholders}"
    assert "RoboDojo" not in tex and "robodojo" not in tex.lower(), "FORBIDDEN: RoboDojo found in main.tex!"

    gf = au["gate_fail_counts"]
    vd = au["verdict_distribution"]
    p1a_0 = th["prop1a_stopping_time_censoring"][0]
    p1b_3 = th["prop1b_clustered_ess_pac_collapse"][3]
    p2a_2 = th["prop2_functional_cp_distortions"]["prop2a_same_split_self_capping"][2]
    p3a_3 = th["prop3_closed_loop_selection_and_aci"]["prop3a_multi_candidate_selection"][3]

    aloha_hw = rr["exp3a_dynamics_ess_and_censoring"][0]
    xarm_ds = rr["exp3a_dynamics_ess_and_censoring"][1]
    lib_seer = rr["exp3b_variable_horizon_runtime_monitoring"]["seer_same_split_self_capping_audit"]
    lib_hns = rr["exp3b_variable_horizon_runtime_monitoring"]["hide_and_seek_padding_vs_active_set_audit"]
    p_agg = pd_res["aggregate_5seed"]

    checks: list[tuple[str, str]] = [
        ("num_papers_audited", str(au["num_papers_audited"])),
        ("broken_cert_count", f"{vd['BROKEN_CERTIFICATE']}/18"),
        ("g1_fail_count", f"{gf['G1_EpisodeExchangeability']}/18"),
        ("g2_fail_count", f"{gf['G2_SplitAndAlphaIntegrity']}/18"),
        ("g3_fail_count", f"{gf['G3_CensoringAndHorizonAlignment']}/18"),
        ("g4_fail_count", f"{gf['G4_ClosedLoopAndSelectionValidity']}/18"),
        ("g5_fail_count", f"{gf['G5_FiniteSampleResolution']}/18"),
        ("prop1a_emp_gap_pct", f"{100.0 * p1a_0['emp_undercoverage_gap']:.2f}"),
        ("prop1a_cf_gap_pct", f"{100.0 * p1a_0['closed_form_censor_gap']:.2f}"),
        ("prop1b_pac_fail_pct", f"{100.0 * p1b_3['naive_pac_certificate_failure_rate']:.2f}"),
        ("prop2a_same_split_pct", f"{100.0 * p2a_2['emp_violation_same_split']:.2f}"),
        ("prop2a_disjoint_pct", f"{100.0 * p2a_2['emp_violation_disjoint_split']:.2f}"),
        ("prop3a_passive_viol_pct", f"{100.0 * p3a_3['viol_passive_shield']:.2f}"),
        ("prop3a_postsel_viol_pct", f"{100.0 * p3a_3['viol_certcard_post_selection']:.2f}"),
        ("aloha_hw_pac_fail_pct", f"{100.0 * aloha_hw['empirical_naive_95pac_failure_rate']:.1f}"),
        ("aloha_hw_certcard_anytime_pct", f"{100.0 * aloha_hw['censored_episode_anytime_violation_mean']['certcard_rollout_supremum']:.2f}"),
        ("xarm_pooled_anytime_pct", f"{100.0 * xarm_ds['censored_episode_anytime_violation_mean']['flawed_step_pooled']:.2f}"),
        ("xarm_certcard_anytime_pct", f"{100.0 * xarm_ds['censored_episode_anytime_violation_mean']['certcard_rollout_supremum']:.2f}"),
        ("libero_seer_same_fpr_pct", f"{100.0 * lib_seer['same_split_test_fpr']:.2f}"),
        ("libero_seer_disjoint_fpr_pct", f"{100.0 * lib_seer['disjoint_split_test_fpr']:.2f}"),
        ("libero_seer_inflation_x", f"{lib_seer['fpr_inflation_ratio']:.2f}"),
        ("libero_maxcp_tpr_pct", f"{100.0 * lib_hns['veto1_constant_maxcp_fault_tpr']:.2f}"),
        ("panda_unshielded_viol_pct", f"{100.0 * p_agg['unshielded_nominal']['violation_rate_mean']:.1f}"),
        ("panda_step_pooled_viol_pct", f"{100.0 * p_agg['flawed_step_pooled_estop']['violation_rate_mean']:.1f}"),
        ("panda_passive_presel_viol_pct", f"{100.0 * p_agg['flawed_passive_preselection']['violation_rate_mean']:.1f}"),
        ("panda_certcard_viol_pct", f"{100.0 * p_agg['certcard_closedloop_rollout']['violation_rate_mean']:.1f}"),
        ("panda_certcard_sr_pct", f"{100.0 * p_agg['certcard_closedloop_rollout']['safe_success_rate_mean']:.1f}"),
    ]

    missing = [(name, tok) for name, tok in checks if tok not in tex]
    assert not missing, f"Number mismatches between JSON results and main.tex: {missing}"

    print(
        f"RED-TEAM NUMBER AUDIT PASSED: {len(checks)}/{len(checks)} exact JSON-to-LaTeX numbers verified, "
        "0 placeholders, 0 RoboDojo."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
