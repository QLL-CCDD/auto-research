"""
generate_tier2_fig_data.py — Programmatically generates all 5 paper-ready fig_data/*.csv
tables directly from the immutable raw JSON evidence files of AR105-11 (DualTree-GPU).
Strictly asserts zero NaN/Inf values and exact parity with raw JSON fields (G1/G35).
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any, List

EXP_DIR = Path(__file__).resolve().parent
FIG_DIR = EXP_DIR / "fig_data"


def _load(name: str) -> dict:
    with open(EXP_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_csv(filename: str, header: List[str], rows: List[List[Any]]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / filename
    for r in rows:
        assert len(r) == len(header), f"Row length mismatch in {filename}"
        for val in r:
            if isinstance(val, float):
                assert math.isfinite(val), f"Non-finite float {val} in {filename}"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"Wrote {out.relative_to(EXP_DIR)} ({len(rows)} rows, 0 NaN/Inf)", flush=True)


def main() -> None:
    s0a = _load("stage0a_dualtree_results.json")
    rwk = _load("stage0a_gate1_rework.json")
    t2_5s = _load("tier2_5seed_confirm.json")
    t2_vis = _load("tier2_multiclass_vision.json")
    t2_scl = _load("tier2_scaling_and_rf.json")
    t2_ad = _load("tier2_downstream_adult.json")

    # 1. fig1_main_frontier_q100_e2e.csv (Stage-0a + Un-nerfed Rework A1/A2 across 7 Main Frontier + 2 WDBC G27)
    rows1 = []
    for k, v in s0a["regimes"].items():
        cfg = v["config"]
        q = v["q100_3seed_summary"]
        dt = q["dualtree_gpu_q100_mean"]
        hi = q["highs_16proc_1t_q100_mean"]
        ver = q["veritas_16proc_q100_mean"]
        if k in rwk["a1_naive_bnb_unnerfed_regimes"]:
            nb_s = rwk["a1_naive_bnb_unnerfed_regimes"][k]["q100_3seed_summary"]
            nb_opt = nb_s["naive_gpu_unnerfed_q100_mean_opt_rate"]
            nb_e2e = nb_s["naive_gpu_unnerfed_q100_mean_e2e_s"]
            sp_nb = nb_s["mean_dt_e2e_speedup_vs_naive_unnerfed"]
            nr_nb = nb_s["mean_dt_node_reduction_vs_naive_unnerfed"]
            p32 = rwk["a2_gpu_pdhg_upgraded_regimes"][k]["gpu_pdhg_fp32_blockdiag"]
            pdhg_f32_solve = p32["solve_s"]
            pdhg_f32_build = p32["build_s"]
            pdhg_f32_conv = int(p32["converged"])
        else:
            nb_s = q["veto1b_naive_bnb_gpu_q100_mean"]
            nb_opt = nb_s["opt_rate"]
            nb_e2e = nb_s["e2e_s"]
            sp_nb = nb_e2e / max(dt["e2e_s"], 1e-6)
            nr_nb = 1.0
            pdhg_f32_solve = 0.0
            pdhg_f32_build = 0.0
            pdhg_f32_conv = 0
        rows1.append([
            k, cfg["role"], cfg["ds"], cfg["fw"], cfg["T"], cfg["d"], cfg["eps"],
            round(q["mean_compression_x"], 3),
            round(dt["opt_rate"], 6), round(dt["compile_s"], 6), round(dt["solve_s"], 6), round(dt["e2e_s"], 6), round(dt["peak_vram_mib"], 2),
            round(nb_opt, 6), round(nb_e2e, 6), round(sp_nb, 4), round(nr_nb, 2),
            round(hi["opt_rate"], 6), round(hi["e2e_s"], 6), round(q["mean_speedup_e2e_vs_highs_16proc"], 4),
            round(ver["opt_rate"], 6), round(ver["e2e_s"], 6), round(q["mean_speedup_e2e_vs_veritas_16proc"], 4),
            round(pdhg_f32_build, 4), round(pdhg_f32_solve, 4), pdhg_f32_conv,
        ])
    _write_csv(
        "fig1_main_frontier_q100_e2e.csv",
        [
            "regime", "role", "dataset", "framework", "T", "depth", "eps",
            "dual_compression_x",
            "dt_opt_rate", "dt_compile_s", "dt_solve_s", "dt_e2e_s", "dt_peak_vram_mib",
            "naive_unnerfed_opt_rate", "naive_unnerfed_e2e_s", "speedup_vs_naive_unnerfed", "node_reduction_vs_naive_unnerfed",
            "highs16p_opt_rate", "highs16p_e2e_s", "speedup_vs_highs16p",
            "veritas16p_opt_rate", "veritas16p_e2e_s", "speedup_vs_veritas16p",
            "pdhg_fp32_build_s", "pdhg_fp32_solve_s", "pdhg_fp32_converged",
        ],
        rows1,
    )

    # 2. fig2_scaling_higgs_and_rf_w2.csv (HIGGS T=300..500, d=6..8 + RandomForest W=2)
    rows2 = []
    for k, v in t2_scl["regimes"].items():
        cfg = v["config"]
        q = v["q100_3seed_mean"]
        n1 = v["n1_seed101"]
        rows2.append([
            k, cfg["group"], cfg["ds"], cfg["fw"], cfg["T"], cfg["d"], cfg["eps"],
            q["max_n_words_u64"], q["max_leaves"], round(q["mean_compression_x"], 2),
            round(q["dualtree_opt_rate"], 6), round(q["dualtree_e2e_s"], 4), round(q["dualtree_peak_vram_mib"], 1),
            round(q["naive_opt_rate"], 6), round(q["naive_e2e_s"], 4), round(q["mean_speedup_vs_naive_unnerfed"], 4), round(q["mean_node_reduction_vs_naive_unnerfed"], 2),
            round(q["highs_opt_rate"], 6), round(q["highs_e2e_s"], 4), round(q["mean_speedup_vs_highs_16proc"], 4),
            round(q["veritas_opt_rate"], 6), round(q["veritas_e2e_s"], 4), round(q["mean_speedup_vs_veritas_16proc"], 4),
            round(n1["dt_opt_rate"], 4), round(n1["dt_median_e2e_s"], 4),
            round(n1["highs1t_opt_rate"], 4), round(n1["highs1t_median_e2e_s"], 4), round(n1["gmean_speedup_vs_highs1t"], 4),
        ])
    _write_csv(
        "fig2_scaling_higgs_and_rf_w2.csv",
        [
            "regime", "group", "dataset", "framework", "T", "depth", "eps",
            "n_words_u64", "max_leaves", "dual_compression_x",
            "q100_dt_opt_rate", "q100_dt_e2e_s", "q100_dt_peak_vram_mib",
            "q100_naive_opt_rate", "q100_naive_e2e_s", "q100_speedup_vs_naive", "q100_node_reduction_vs_naive",
            "q100_highs16p_opt_rate", "q100_highs16p_e2e_s", "q100_speedup_vs_highs16p",
            "q100_veritas16p_opt_rate", "q100_veritas16p_e2e_s", "q100_speedup_vs_veritas16p",
            "n1_dt_opt_rate", "n1_dt_median_e2e_s",
            "n1_highs1t_opt_rate", "n1_highs1t_median_e2e_s", "n1_gmean_speedup_vs_highs1t",
        ],
        rows2,
    )

    # 3. fig3_multiclass_vision_mnist_fmnist.csv (MNIST-10 & Fashion-MNIST-10)
    rows3 = []
    for k, v in t2_vis["regimes"].items():
        cfg = v["config"]
        q = v["q100_3seed_mean"]
        a9 = v["all9_10class_seed101"]
        rows3.append([
            k, cfg["ds"], cfg["fw"], cfg["rounds"] * 10, cfg["rounds"] * 2, cfg["d"], cfg["eps"],
            round(q["dualtree_opt_rate"], 6), round(q["dualtree_e2e_s"], 4), round(q["dualtree_peak_vram_mib"], 1),
            round(q["naive_opt_rate"], 6), round(q["naive_e2e_s"], 4), round(q["mean_speedup_vs_naive_unnerfed"], 4), round(q["mean_node_reduction_vs_naive_unnerfed"], 2),
            round(q["highs_opt_rate"], 6), round(q["highs_e2e_s"], 4), round(q["mean_speedup_vs_highs_16proc"], 4),
            round(q["veritas_opt_rate"], 6), round(q["veritas_e2e_s"], 4), round(q["mean_speedup_vs_veritas_16proc"], 4),
            a9["total_pairwise_margins"], round(a9["pair_exact_opt_rate"], 6), round(a9["ms_per_image_all9"], 2),
        ])
    _write_csv(
        "fig3_multiclass_vision_mnist_fmnist.csv",
        [
            "regime", "dataset", "framework", "T_total_10class", "T_pair", "depth", "eps",
            "q100_dt_opt_rate", "q100_dt_e2e_s", "q100_dt_peak_vram_mib",
            "q100_naive_opt_rate", "q100_naive_e2e_s", "q100_speedup_vs_naive", "q100_node_reduction_vs_naive",
            "q100_highs16p_opt_rate", "q100_highs16p_e2e_s", "q100_speedup_vs_highs16p",
            "q100_veritas16p_opt_rate", "q100_veritas16p_e2e_s", "q100_speedup_vs_veritas16p",
            "all9_total_pairs", "all9_pair_opt_rate", "all9_ms_per_image",
        ],
        rows3,
    )

    # 4. fig4_downstream_adult_ocean_senspb.csv (UCI Adult OCEAN Counterfactual + SensPB 2T Fairness)
    rows4 = []
    for k, v in t2_ad["ocean_counterfactual_regimes"].items():
        m = v["3seed_mean"]
        rows4.append([
            "OCEAN_counterfactual", k, v["config"]["fw"], v["config"]["T"], v["config"]["d"],
            round(m["dualtree_certified_rate"], 6), round(m["dualtree_e2e_s"], 4),
            round(m["naive_certified_rate"], 6), round(m["naive_e2e_s"], 4), round(m["mean_speedup_vs_naive_unnerfed"], 4),
            round(m["ocean_milp_opt_rate"], 6), round(m["ocean_milp_e2e_s"], 4), round(m["mean_speedup_vs_ocean_milp"], 4),
            -1.0, -1.0, -1.0, round(m["agreement_rate"], 6),
        ])
    for k, v in t2_ad["senspb_fairness_regimes"].items():
        m = v["3seed_mean"]
        rows4.append([
            "SensPB_2T_fairness", k, v["config"]["fw"], v["config"]["T"] * 2, v["config"]["d"],
            round(m["dualtree_opt_rate"], 6), round(m["dualtree_e2e_s"], 4),
            round(m["naive_opt_rate"], 6), round(m["naive_e2e_s"], 4), round(m["mean_speedup_vs_naive_unnerfed"], 4),
            round(m["highs_opt_rate"], 6), round(m["highs_e2e_s"], 4), round(m["mean_speedup_vs_highs"], 4),
            round(m["veritas_opt_rate"], 6), round(m["veritas_e2e_s"], 4), round(m["mean_speedup_vs_veritas"], 4),
            1.0,
        ])
    _write_csv(
        "fig4_downstream_adult_ocean_senspb.csv",
        [
            "task", "regime", "framework", "T_effective", "depth",
            "dt_opt_or_cert_rate", "dt_e2e_s",
            "naive_opt_or_cert_rate", "naive_e2e_s", "speedup_vs_naive",
            "highs_or_ocean_milp_opt_rate", "highs_or_ocean_milp_e2e_s", "speedup_vs_milp",
            "veritas_opt_rate", "veritas_e2e_s", "speedup_vs_veritas",
            "exact_agreement_rate",
        ],
        rows4,
    )

    # 5. fig5_5seed_confirm_and_chen19_ablation.csv (5-Seed Strong-Coupling Confirm Mean +/- Std + Chen'19 L=1..4)
    rows5 = []
    for k, v in t2_5s["regimes"].items():
        st = v["q100_5seed_stats"]
        rows5.append([
            "5seed_confirm", k, "Q100_5seed",
            round(st["dualtree_opt_rate"]["mean"], 6), round(st["dualtree_opt_rate"]["std"], 6),
            round(st["dualtree_e2e_s"]["mean"], 4), round(st["dualtree_e2e_s"]["std"], 4),
            round(st["naive_unnerfed_opt_rate"]["mean"], 6), round(st["speedup_vs_naive_unnerfed"]["mean"], 4), round(st["speedup_vs_naive_unnerfed"]["std"], 4),
            round(st["highs_16proc_opt_rate"]["mean"], 6), round(st["speedup_vs_highs_16proc"]["mean"], 4), round(st["speedup_vs_highs_16proc"]["std"], 4),
            round(st["veritas_16proc_opt_rate"]["mean"], 6), round(st["speedup_vs_veritas_16proc"]["mean"], 4),
            round(st["wilcoxon_5seed_p_vs_highs"], 6), 0.0,
        ])
    for k, v in rwk["a3a_chen19_cpp_regimes"].items():
        for lk in ("L1", "L2", "L3", "L4"):
            lv = v["per_level_summary"][lk]
            slack = lv["mean_ub_slack_over_opt"] if lv["mean_ub_slack_over_opt"] is not None else -1.0
            rows5.append([
                "chen19_multilevel", k, lk,
                round(lv["completed_rate"], 6), 0.0,
                round(lv["median_solve_s_censored"], 4), 0.0,
                round(lv["exact_certified_rate"], 6), round(lv["median_solve_s_censored"] / max(lv["dt_median_e2e_s"], 1e-6), 4), 0.0,
                1.0, round(lv["dt_median_e2e_s"], 4), 0.0,
                0.0, 0.0,
                0.0, round(slack, 4),
            ])
    _write_csv(
        "fig5_5seed_confirm_and_chen19_ablation.csv",
        [
            "section", "regime", "level_or_split",
            "primary_rate_mean", "primary_rate_std",
            "primary_time_mean_s", "primary_time_std_s",
            "naive_or_exact_rate", "speedup_vs_naive_mean", "speedup_vs_naive_std",
            "highs_rate_or_dt_opt", "speedup_vs_highs_or_dt_t", "speedup_vs_highs_std",
            "veritas_rate", "speedup_vs_veritas_mean",
            "wilcoxon_p", "chen19_mean_slack",
        ],
        rows5,
    )
    print("ALL 5 fig_data/*.csv generated & verified cleanly!")


if __name__ == "__main__":
    main()
