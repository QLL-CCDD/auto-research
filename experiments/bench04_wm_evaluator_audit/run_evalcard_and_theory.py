#!/usr/bin/env python3
"""Run WM-EvalCard 5-Gate Certification on all 16 audited suites + Proposition 1 & 2 exact bounds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from wm_evalcard import audit_evaluator_record, composite_mde_pp, required_trials_for_mde

OUT = ROOT / "results"
gate_b = json.loads((OUT / "gateB_16paper_audit.json").read_text(encoding="utf-8"))
M = gate_b["modules"]


def build_16_suite_records() -> list[dict]:
    m1 = M["1_worldeval_2505_19017"]
    m2 = M["2_worldgym_2506_00613"]
    m3 = M["3_ctrlworld_polaris_dworldeval"]
    m4 = M["4_wow_eval_2601_04137"]
    m5 = M["5_worldinworld_2510_18135"]
    m6a = M["6a_worldarena1_2602_08971"]
    m6b = M["6b_worldarena2_2605_17912"]
    m7 = M["7_physics_judges_quad"]
    m8 = M["8_structural_triad"]

    return [
        {
            "suite_name": "WorldEval",
            "arxiv_id": "2505.19017",
            "role": "Policy Evaluator (Video WM)",
            "self_bootstrap_leakage": m1["self_bootstrap_finetune_leakage_disclosed"],
            "failure_to_shuffled_ratio": m3["dworldeval_2604_22152"]["wm_lpips_expert_vs_failure"]["WorldEval"]["ratio_to_shuffled_action_baseline"],
            "competitive_tau": m1["per_task"]["TaskA_Bowl"]["nonzero_sr_ckpts"]["tau"],
            "top1_regret_pp": abs(m1["per_task"]["TaskA_Bowl"]["dexvla_vs_pi0_final"]["fid_inverted_sr_gap_pp"]),
        },
        {
            "suite_name": "WorldGym",
            "arxiv_id": "2506.00613",
            "role": "Policy Evaluator (Video WM + VLM)",
            "failure_to_shuffled_ratio": m3["dworldeval_2604_22152"]["wm_lpips_expert_vs_failure"]["WorldGym"]["ratio_to_shuffled_action_baseline"],
            "competitive_tau": m2["close_competitors_rt1x_octo_34_cells"]["tau"],
            "top1_regret_pp": m2["worst_cell_error"]["abs_err_pp"],
            "adjacent_indist_pct": m2["real_n10_adjacent_indistinguishability"]["fisher_indist_pct"],
            "n_trials": 10,
            "judge_kappa": round(m2["vlm_reward_gpt4o_rt1"]["tp"] - m2["vlm_reward_gpt4o_rt1"]["fp"], 3),
        },
        {
            "suite_name": "Ctrl-World",
            "arxiv_id": "2510.10125",
            "role": "Policy Evaluator (Multi-View WM)",
            "contact_collapse_pp": abs(m3["ctrlworld_2510_10125"]["max_underestimation_pp"]),
            "single_policy_family_only": m3["ctrlworld_2510_10125"]["single_policy_family_only"],
            "unseen_mmrv": m3["polaris_2512_16881"]["ctrl_world_unseen_scenes_mmrv"],
        },
        {
            "suite_name": "PolaRiS (WM Track)",
            "arxiv_id": "2512.16881",
            "role": "Independent Real-vs-WM Audit",
            "unseen_mmrv": m3["polaris_2512_16881"]["ctrl_world_unseen_scenes_mmrv"],
            "n_trials": 20,
            "adjacent_indist_pct": None,
        },
        {
            "suite_name": "dWorldEval",
            "arxiv_id": "2604.22152",
            "role": "Failure-Aware Video WM Evaluator",
            "failure_to_shuffled_ratio": m3["dworldeval_2604_22152"]["wm_lpips_expert_vs_failure"]["Ours"]["ratio_to_shuffled_action_baseline"],
        },
        {
            "suite_name": "WoW-World-Eval",
            "arxiv_id": "2601.04137",
            "role": "22-Metric WM Bench + Real IDM",
            "competitive_tau": m4["correlations_vs_real_idm"]["overall"]["nonzero_5"]["tau"],
            "top1_regret_pp": m4["correlations_vs_real_idm"]["overall"]["nonzero_5"]["top1_regret"],
            "cross_role_tau": m4["correlations_vs_real_idm"]["planning_dag"]["nonzero_5"]["tau"],
            "pools_orthogonal_roles": True,
        },
        {
            "suite_name": "World-in-World",
            "arxiv_id": "2510.18135",
            "role": "Closed-Loop 4-Role WM Bench",
            "cross_role_tau": m5["post_train_6_wms_cross_role"]["AR_vs_AEQA"]["tau"],
            "pools_orthogonal_roles": False,
        },
        {
            "suite_name": "WorldArena 1.0",
            "arxiv_id": "2602.08971",
            "role": "16-Metric WM Bench + Engine/Plan",
            "competitive_tau": m6a["key_dims"]["ActionFollow"]["vs_action_planner"]["tau"],
            "cross_role_tau": m6a["engine_vs_planner"]["tau"],
            "pools_orthogonal_roles": True,
        },
        {
            "suite_name": "WorldArena 2.0",
            "arxiv_id": "2605.17912",
            "role": "Cross-Platform + WM-RL Bench",
            "competitive_tau": m6b["cross_platform_planner"]["RoboTwin_vs_Real"]["tau"],
            "anchor_replication_inflation": m6b["wm_rl_anchor_inflation"]["pearson_r_inflation"],
            "adjacent_indist_pct": m6b["real_n10_indistinguishability"]["pooled_all_4_real_tasks"]["fisher_indist_pct"],
            "n_trials": 10,
            "judge_kappa": 1.0,
        },
        {
            "suite_name": "RoboTrustBench",
            "arxiv_id": "2606.01600",
            "role": "Trustworthiness & MLLM-Judge Bench",
            "competitive_tau": m7["robotrust_2606_01600"]["judge_vs_human"]["GPT-5-mini"]["Normal"]["tau"],
            "physics_judge_tau": m7["robotrust_2606_01600"]["table10_phys_4dim_tau"]["GPT-5.4"]["mean_phys_4_stc_ir"],
        },
        {
            "suite_name": "WorldPhy",
            "arxiv_id": "2611.34130",
            "role": "Physics Fidelity & Reward Bench",
            "competitive_tau": m7["worldphy_2611_34130"]["cross_bench_wp_vs_wow_real_idm"]["tau"],
            "baselines_beating_chance": m7["worldphy_2611_34130"]["pairwise_50_human_alignment"]["unseen_generators"]["baselines_beating_50pct_p05"],
        },
        {
            "suite_name": "VideoPhy-2",
            "arxiv_id": "2503.06800",
            "role": "Action Physical Commonsense Bench",
            "auto_rater_unseen_pc_r": m7["videophy2_2503_06800"]["max_baseline_pc_r"],
        },
        {
            "suite_name": "WorldModelBench",
            "arxiv_id": "2502.20694",
            "role": "Application-Driven Video WM Bench",
            "auto_rater_unseen_pc_r": m7["worldmodelbench_2502_20694"]["mean_vbench_phys_corr"],
        },
        {
            "suite_name": "DetectingIsNotChoosing",
            "arxiv_id": "2611.29553",
            "role": "WM Safety Decision Audit",
            "within_decision_auroc": m8["detect_not_choose_2611_29553"]["within_decision_auroc_range"][1],
        },
        {
            "suite_name": "RankRight",
            "arxiv_id": "2611.01139",
            "role": "Certified Real-Audit Allocation",
            "audit_budget_saving": m8["rankright_2611_01139"]["verdicts"]["cheetah-run"]["h2_saving"],
        },
        {
            "suite_name": "WorldLeague",
            "arxiv_id": "2611.30989",
            "role": "Closed-Loop Physical Agency Bench",
            "competitive_tau": m8["worldleague_2611_30989"]["mean_qa_vs_physical_success_8vlms"]["tau"],
            "qa100_zero_phys_pct": m8["worldleague_2611_30989"]["qa100_zero_physical_credit_pct"],
        },
    ]


def verify_propositions() -> dict:
    # Proposition 1 numerical verification:
    # Pool of K_comp=5 competitive policies (real SR in [0.55..0.85]) where evaluator has
    # negative competitive correlation (tau = -0.20) due to architecture bias, plus m floor policies (SR=0, proxy=-400).
    real_comp = np.array([0.85, 0.78, 0.72, 0.64, 0.56])
    proxy_comp = np.array([-74.0, -70.0, -78.0, -60.0, -58.0])  # anti-correlated competitive regime (higher = better)
    tau_comp = float(stats.kendalltau(proxy_comp, real_comp).statistic)
    r_comp = float(stats.pearsonr(proxy_comp, real_comp).statistic)
    prop1_sweep = []
    for m_floor in [0, 1, 2, 3, 4]:
        for floor_gap in [40.0, 120.0, 420.0]:
            if m_floor == 0 and floor_gap != 40.0:
                continue
            r_all = np.concatenate([real_comp, np.zeros(m_floor)])
            p_all = np.concatenate([proxy_comp, np.full(m_floor, -68.0 - floor_gap)])
            prop1_sweep.append({
                "m_floor": m_floor,
                "floor_gap": floor_gap,
                "pooled_r": round(float(stats.pearsonr(p_all, r_all).statistic), 4),
                "pooled_tau": round(float(stats.kendalltau(p_all, r_all).statistic), 4),
                "competitive_tau": round(tau_comp, 4),
                "competitive_r": round(r_comp, 4),
            })

    # Proposition 2 exact composite MDE & required trials grid
    kappas = [
        ("Human_Oracle", 1.00),
        ("WorldGym_GPT4o_RT1", 0.78),
        ("Mid_VLM_Judge", 0.50),
        ("GPT54_Physics_Proxy", 0.20),
        ("Qwen3VL_Physics_Proxy", 0.05),
    ]
    n_grid = [10, 20, 50, 100, 200, 500]
    mde_table = {}
    req_n_for_10pp = {}
    for label, kj in kappas:
        mde_table[label] = {f"n={n}": composite_mde_pp(n, kj) for n in n_grid}
        req_n_for_10pp[label] = {
            "kappa_J": kj,
            "effective_sample_retention": round(kj ** 2, 4),
            "n_for_10pp_mde": required_trials_for_mde(10.0, kj),
            "n_for_20pp_mde": required_trials_for_mde(20.0, kj),
        }

    return {
        "proposition1_floor_inflation_sweep": prop1_sweep,
        "proposition2_composite_mde_grid_pp": mde_table,
        "proposition2_required_trials": req_n_for_10pp,
    }


def main() -> None:
    recs = build_16_suite_records()
    (OUT / "wm_evalcard_manifest_16suites.json").write_text(json.dumps(recs, indent=2, ensure_ascii=False), encoding="utf-8")
    reports = [audit_evaluator_record(r).to_dict() for r in recs]
    (OUT / "wm_evalcard_16suites.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")

    theory = verify_propositions()
    (OUT / "theory_bounds.json").write_text(json.dumps(theory, indent=2, ensure_ascii=False), encoding="utf-8")

    certified = sum(1 for r in reports if r["overall_verdict"] == "CERTIFIED")
    provisional = sum(1 for r in reports if r["overall_verdict"] == "PROVISIONAL")
    not_cert = sum(1 for r in reports if r["overall_verdict"] == "NOT_CERTIFIED")
    gate_fail_counts = {}
    for r in reports:
        for g in r["gates"]:
            gate_fail_counts.setdefault(g["gate"], {"PASS": 0, "FAIL": 0, "UNREPORTED": 0})[g["status"]] += 1

    print(f"=== WM-EVALCARD 16-SUITE CERTIFICATION: CERTIFIED={certified}/16 | PROVISIONAL={provisional}/16 | NOT_CERTIFIED={not_cert}/16 ===")
    for r in reports:
        gs = " | ".join(f"{g['gate'][:2]}:{g['status'][0]}({g['metric']})" for g in r["gates"])
        print(f"  [{r['overall_verdict']:13s}] {r['suite_name']:22s} ({r['arxiv_id']}): {gs}")
    print("Gate breakdown:", json.dumps(gate_fail_counts, ensure_ascii=False))
    print("Proposition 2 required trials for 10pp MDE:", json.dumps(theory["proposition2_required_trials"], ensure_ascii=False))


if __name__ == "__main__":
    main()
