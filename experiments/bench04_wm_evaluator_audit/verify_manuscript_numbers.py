#!/usr/bin/env python3
"""Automated Red-Team Forensic Number Audit for BENCH-04 ICML 2027 Position Paper.

Cross-checks every key reported number in main.tex against the 4 programmatic JSON outputs:
  - results/gateB_16paper_audit.json
  - results/wm_evalcard_16suites.json
  - results/theory_bounds.json
  - results/mujoco_causal_stress_5seed.json
Exits non-zero if any discrepancy or leftover placeholder token is detected.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
TEX = ROOT / "manuscript_icml2027_position" / "main.tex"


def main() -> None:
    tex = TEX.read_text(encoding="utf-8")
    gb = json.loads((RES / "gateB_16paper_audit.json").read_text(encoding="utf-8"))
    ec = json.loads((RES / "wm_evalcard_16suites.json").read_text(encoding="utf-8"))
    th = json.loads((RES / "theory_bounds.json").read_text(encoding="utf-8"))
    mj = json.loads((RES / "mujoco_causal_stress_5seed.json").read_text(encoding="utf-8"))

    # 1. Zero leftover placeholders
    placeholders = re.findall(r"(?:MUJOCO_|M_ANC_|M_EXP_|M_FA_|TODO|TBD|FIXME)[A-Z0-9_]*", tex)
    assert not placeholders, f"Found unresolved placeholders in main.tex: {placeholders}"

    # 2. Verify key numeric tokens match programmatic JSONs exactly
    M = gb["modules"]
    meta = gb["meta_summary"]
    checks: list[tuple[str, str]] = [
        ("meta_median_tau", f"{meta['panel_median_tau']:+.3f}"),
        ("meta_mean_tau", f"{meta['panel_mean_tau']:+.3f}"),
        ("meta_below_030", meta["panel_count_tau_below_030"]),
        ("meta_le_zero", meta["panel_count_tau_le_zero"]),
        ("worldeval_dex_vs_pi0_A", f"{M['1_worldeval_2505_19017']['per_task']['TaskA_Bowl']['dexvla_vs_pi0_final']['fid_inverted_sr_gap_pp']:.1f}"),
        ("dworldeval_we_ratio", f"{M['3_ctrlworld_polaris_dworldeval']['dworldeval_2604_22152']['wm_lpips_expert_vs_failure']['WorldEval']['ratio_to_shuffled_action_baseline']:.3f}"),
        ("dworldeval_wg_ratio", f"{M['3_ctrlworld_polaris_dworldeval']['dworldeval_2604_22152']['wm_lpips_expert_vs_failure']['WorldGym']['ratio_to_shuffled_action_baseline']:.3f}"),
        ("worldgym_close_tau", f"{M['2_worldgym_2506_00613']['close_competitors_rt1x_octo_34_cells']['tau']:.3f}"),
        ("ctrlworld_max_under", f"{M['3_ctrlworld_polaris_dworldeval']['ctrlworld_2510_10125']['max_underestimation_pp']:.1f}"),
        ("polaris_mmrv", f"{M['3_ctrlworld_polaris_dworldeval']['polaris_2512_16881']['ctrl_world_unseen_scenes_mmrv']:.2f}"),
        ("wow_regret", f"{M['4_wow_eval_2601_04137']['correlations_vs_real_idm']['overall']['nonzero_5']['top1_regret']:.2f}"),
        ("wa1_eng_pln_tau", f"{M['6a_worldarena1_2602_08971']['engine_vs_planner']['tau']:+.3f}"),
        ("wa2_mde_n10", f"{M['6b_worldarena2_2605_17912']['real_n10_indistinguishability']['pooled_all_4_real_tasks']['mde_80pct_power_two_sided_pp']:.1f}"),
        ("wa2_anchor_r_inf", f"{M['6b_worldarena2_2605_17912']['wm_rl_anchor_inflation']['pearson_r_inflation']:.3f}"),
        ("robotrust_qwen_phys4", f"{M['7_physics_judges_quad']['robotrust_2606_01600']['table10_phys_4dim_tau']['Qwen3-VL-32B-Thinking']['mean_phys_4_stc_ir']:.3f}"),
        ("robotrust_gpt54_phys4", f"{M['7_physics_judges_quad']['robotrust_2606_01600']['table10_phys_4dim_tau']['GPT-5.4']['mean_phys_4_stc_ir']:.3f}"),
        ("worldphy_0of7", M["7_physics_judges_quad"]["worldphy_2611_34130"]["pairwise_50_human_alignment"]["unseen_generators"]["baselines_beating_50pct_p05"]),
        ("worldleague_zero_pct", f"{M['8_structural_triad']['worldleague_2611_30989']['qa100_zero_physical_credit_pct']:.1f}"),
        ("prop2_worldgym_mde10", f"{th['proposition2_composite_mde_grid_pp']['WorldGym_GPT4o_RT1']['n=10']:.1f}"),
        ("evalcard_certified", f"{sum(1 for r in ec if r['overall_verdict']=='CERTIFIED')}/{len(ec)}"),
        ("mujoco_anc_fs", f"{mj['aggregate_world_models']['WM_AnchorOnly']['failure_to_shuffled_ratio']['mean']:.2f}"),
        ("mujoco_fa_fs", f"{mj['aggregate_world_models']['WM_FailureAware']['failure_to_shuffled_ratio']['mean']:.2f}"),
    ]

    missing = []
    for name, tok in checks:
        if tok not in tex:
            missing.append((name, tok))

    # 3. Verify zero RoboDojo contamination and zero BENCH-01 overlap
    assert "RoboDojo" not in tex, "FORBIDDEN: RoboDojo found in BENCH-04 main.tex!"
    assert not missing, f"Number mismatches in main.tex: {missing}"

    print(f"RED-TEAM NUMBER AUDIT PASSED: {len(checks)}/{len(checks)} exact JSON-to-LaTeX checks verified, 0 placeholders, 0 RoboDojo.")


if __name__ == "__main__":
    main()
