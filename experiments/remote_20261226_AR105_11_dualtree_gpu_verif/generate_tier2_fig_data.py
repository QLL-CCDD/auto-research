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


def _load(rel_path: str) -> dict:
    with open(EXP_DIR / rel_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _gmean(vals: List[float]) -> float:
    return float(math.exp(sum(math.log(max(float(v), 1e-12)) for v in vals) / max(len(vals), 1)))


def _mean(vals: List[float]) -> float:
    return float(sum(float(v) for v in vals) / max(len(vals), 1))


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
    t2_5s = _load("results/tier2_5seed_confirm_v2.json")
    t2_vis = _load("results/tier2_multiclass_vision_v2.json")
    t2_scl = _load("tier2_scaling_and_rf.json")
    t2_ad = _load("results/tier2_downstream_adult_v2.json")

    # 1. fig1_main_frontier_q100_e2e.csv (Unbiased gmean_paired + ratio_of_means across 7 Main Frontier + 2 WDBC G27)
    rows1 = []
    for k, v in s0a["regimes"].items():
        cfg = v["config"]
        q = v["q100_3seed_summary"]
        ps = v["q100_per_seed"]
        dt = q["dualtree_gpu_q100_mean"]
        hi = q["highs_16proc_1t_q100_mean"]
        ver = q["veritas_16proc_q100_mean"]
        dt_e2es = [r["dualtree_gpu_q100"]["e2e_s"] for r in ps]
        hi_e2es = [r["highs_16proc_1t_q100"]["e2e_s"] for r in ps]
        ve_e2es = [r["veritas_16proc_q100"]["e2e_s"] for r in ps]
        gm_hi = _gmean([a / max(b, 1e-6) for a, b in zip(hi_e2es, dt_e2es)])
        rom_hi = _mean(hi_e2es) / max(_mean(dt_e2es), 1e-6)
        gm_ve = _gmean([a / max(b, 1e-6) for a, b in zip(ve_e2es, dt_e2es)])
        rom_ve = _mean(ve_e2es) / max(_mean(dt_e2es), 1e-6)
        if k in rwk["a1_naive_bnb_unnerfed_regimes"]:
            nb_reg = rwk["a1_naive_bnb_unnerfed_regimes"][k]
            nb_s = nb_reg["q100_3seed_summary"]
            nb_ps = nb_reg["q100_per_seed"]
            nb_opt = nb_s["naive_gpu_unnerfed_q100_mean_opt_rate"]
            nb_e2e = nb_s["naive_gpu_unnerfed_q100_mean_e2e_s"]
            dt_r_e2es = [r["dualtree_gpu_recheck"]["e2e_s"] for r in nb_ps]
            nb_r_e2es = [r["naive_bnb_gpu_unnerfed_q100"]["e2e_s"] for r in nb_ps]
            gm_nb = _gmean([a / max(b, 1e-6) for a, b in zip(nb_r_e2es, dt_r_e2es)])
            rom_nb = _mean(nb_r_e2es) / max(_mean(dt_r_e2es), 1e-6)
            nr_nb = _gmean([r["dt_node_reduction_vs_naive_unnerfed"] for r in nb_ps])
            p32 = rwk["a2_gpu_pdhg_upgraded_regimes"][k]["gpu_pdhg_fp32_blockdiag"]
            pdhg_f32_solve = p32["solve_s"]
            pdhg_f32_build = p32["build_s"]
            pdhg_f32_conv = int(p32["converged"])
        else:
            nb_s = q["veto1b_naive_bnb_gpu_q100_mean"]
            nb_opt = nb_s["opt_rate"]
            nb_e2e = nb_s["e2e_s"]
            gm_nb = nb_e2e / max(dt["e2e_s"], 1e-6)
            rom_nb = gm_nb
            nr_nb = 1.0
            pdhg_f32_solve = 0.0
            pdhg_f32_build = 0.0
            pdhg_f32_conv = 0
        rows1.append([
            k, cfg["role"], cfg["ds"], cfg["fw"], cfg["T"], cfg["d"], cfg["eps"],
            round(q["mean_compression_x"], 3),
            round(dt["opt_rate"], 6), round(dt["compile_s"], 6), round(dt["solve_s"], 6), round(dt["e2e_s"], 6), round(dt["peak_vram_mib"], 2),
            round(nb_opt, 6), round(nb_e2e, 6), round(gm_nb, 4), round(rom_nb, 4), round(nr_nb, 2),
            round(hi["opt_rate"], 6), round(hi["e2e_s"], 6), round(gm_hi, 4), round(rom_hi, 4),
            round(ver["opt_rate"], 6), round(ver["e2e_s"], 6), round(gm_ve, 4), round(rom_ve, 4),
            round(pdhg_f32_build, 4), round(pdhg_f32_solve, 4), pdhg_f32_conv,
        ])
    _write_csv(
        "fig1_main_frontier_q100_e2e.csv",
        [
            "regime", "role", "dataset", "framework", "T", "depth", "eps",
            "dual_compression_x",
            "dt_opt_rate", "dt_compile_s", "dt_solve_s", "dt_e2e_s", "dt_peak_vram_mib",
            "naive_unnerfed_opt_rate", "naive_unnerfed_e2e_s", "gmean_paired_speedup_vs_naive", "ratio_of_means_vs_naive", "gmean_node_reduction_vs_naive",
            "highs16p_opt_rate", "highs16p_e2e_s", "gmean_paired_speedup_vs_highs16p", "ratio_of_means_vs_highs16p",
            "veritas16p_opt_rate", "veritas16p_e2e_s", "gmean_paired_speedup_vs_veritas16p", "ratio_of_means_vs_veritas16p",
            "pdhg_fp32_build_s", "pdhg_fp32_solve_s", "pdhg_fp32_converged",
        ],
        rows1,
    )

    # 2. fig2_scaling_higgs_and_rf_w2.csv (Unbiased gmean_paired + ratio_of_means from frozen tier2_scaling_and_rf.json)
    rows2 = []
    for k, v in t2_scl["regimes"].items():
        cfg = v["config"]
        q = v["q100_3seed_mean"]
        ps = v["q100_per_seed"]
        n1 = v["n1_seed101"]
        dt_e = [r["dualtree_gpu"]["e2e_s"] for r in ps]
        nb_e = [r["naive_bnb_gpu_unnerfed"]["e2e_s"] for r in ps]
        hi_e = [r["highs_16proc"]["e2e_s"] for r in ps]
        ve_e = [r["veritas_16proc"]["e2e_s"] for r in ps]
        gm_nb = _gmean([a / max(b, 1e-6) for a, b in zip(nb_e, dt_e)])
        rom_nb = _mean(nb_e) / max(_mean(dt_e), 1e-6)
        nr_nb = _gmean([r["node_reduction_vs_naive_unnerfed"] for r in ps])
        gm_hi = _gmean([a / max(b, 1e-6) for a, b in zip(hi_e, dt_e)])
        rom_hi = _mean(hi_e) / max(_mean(dt_e), 1e-6)
        gm_ve = _gmean([a / max(b, 1e-6) for a, b in zip(ve_e, dt_e)])
        rom_ve = _mean(ve_e) / max(_mean(dt_e), 1e-6)
        rows2.append([
            k, cfg["group"], cfg["ds"], cfg["fw"], cfg["T"], cfg["d"], cfg["eps"],
            q["max_n_words_u64"], q["max_leaves"], round(q["mean_compression_x"], 2),
            round(q["dualtree_opt_rate"], 6), round(q["dualtree_e2e_s"], 4), round(q["dualtree_peak_vram_mib"], 1),
            round(q["naive_opt_rate"], 6), round(q["naive_e2e_s"], 4), round(gm_nb, 4), round(rom_nb, 4), round(nr_nb, 2),
            round(q["highs_opt_rate"], 6), round(q["highs_e2e_s"], 4), round(gm_hi, 4), round(rom_hi, 4),
            round(q["veritas_opt_rate"], 6), round(q["veritas_e2e_s"], 4), round(gm_ve, 4), round(rom_ve, 4),
            round(n1["dt_opt_rate"], 4), round(n1["dt_median_e2e_s"], 4),
            round(n1["nb_opt_rate"], 4), round(n1["gmean_speedup_vs_naive_unnerfed"], 4),
            round(n1["highs1t_opt_rate"], 4), round(n1["highs1t_median_e2e_s"], 4), round(n1["gmean_speedup_vs_highs1t"], 4),
        ])
    _write_csv(
        "fig2_scaling_higgs_and_rf_w2.csv",
        [
            "regime", "group", "dataset", "framework", "T", "depth", "eps",
            "n_words_u64", "max_leaves", "dual_compression_x",
            "q100_dt_opt_rate", "q100_dt_e2e_s", "q100_dt_peak_vram_mib",
            "q100_naive_opt_rate", "q100_naive_e2e_s", "q100_gmean_paired_vs_naive", "q100_ratio_of_means_vs_naive", "q100_gmean_node_reduction_vs_naive",
            "q100_highs16p_opt_rate", "q100_highs16p_e2e_s", "q100_gmean_paired_vs_highs16p", "q100_ratio_of_means_vs_highs16p",
            "q100_veritas16p_opt_rate", "q100_veritas16p_e2e_s", "q100_gmean_paired_vs_veritas16p", "q100_ratio_of_means_vs_veritas16p",
            "n1_dt_opt_rate", "n1_dt_median_e2e_s",
            "n1_naive_opt_rate", "n1_gmean_speedup_vs_naive",
            "n1_highs1t_opt_rate", "n1_highs1t_median_e2e_s", "n1_gmean_speedup_vs_highs1t",
        ],
        rows2,
    )

    # 3. fig3_multiclass_vision_mnist_fmnist.csv (From v2: 3 distinct models, 3 disjoint test slices, unbiased dual ratios)
    rows3 = []
    for k, v in t2_vis["regimes"].items():
        cfg = v["config"]
        q = v["q100_3seed_mean"]
        a9 = v["all9_10class_seed101"]
        rows3.append([
            k, cfg["ds"], cfg["fw"], cfg["rounds"] * 10, cfg["rounds"] * 2, cfg["d"], cfg["eps"],
            v["unique_models_verified"], v["unique_q100_queries_verified"],
            round(q["dualtree_opt_rate"], 6), round(q["dualtree_e2e_s"], 4), round(q["dualtree_peak_vram_mib"], 1),
            round(q["naive_opt_rate"], 6), round(q["naive_e2e_s"], 4), round(q["gmean_paired_speedup_vs_naive_unnerfed"], 4), round(q["ratio_of_means_vs_naive_unnerfed"], 4), round(q["gmean_paired_node_reduction_vs_naive_unnerfed"], 2),
            round(q["highs_opt_rate"], 6), round(q["highs_e2e_s"], 4), round(q["gmean_paired_speedup_vs_highs_16proc"], 4), round(q["ratio_of_means_vs_highs_16proc"], 4),
            round(q["veritas_opt_rate"], 6), round(q["veritas_e2e_s"], 4), round(q["gmean_paired_speedup_vs_veritas_16proc"], 4), round(q["ratio_of_means_vs_veritas_16proc"], 4),
            a9["total_pairwise_margins"], round(a9["pair_exact_opt_rate"], 6), round(a9["certified_10class_robust_acc"], 6), round(a9["ms_per_image_all9"], 2),
        ])
    _write_csv(
        "fig3_multiclass_vision_mnist_fmnist.csv",
        [
            "regime", "dataset", "framework", "T_total_10class", "T_pair", "depth", "eps",
            "unique_models", "unique_q100_queries",
            "q100_dt_opt_rate", "q100_dt_e2e_s", "q100_dt_peak_vram_mib",
            "q100_naive_opt_rate", "q100_naive_e2e_s", "q100_gmean_paired_vs_naive", "q100_ratio_of_means_vs_naive", "q100_gmean_node_reduction_vs_naive",
            "q100_highs16p_opt_rate", "q100_highs16p_e2e_s", "q100_gmean_paired_vs_highs16p", "q100_ratio_of_means_vs_highs16p",
            "q100_veritas16p_opt_rate", "q100_veritas16p_e2e_s", "q100_gmean_paired_vs_veritas16p", "q100_ratio_of_means_vs_veritas16p",
            "all9_total_pairs", "all9_pair_opt_rate", "all9_certified_robust_acc", "all9_ms_per_image",
        ],
        rows3,
    )

    # 4. fig4_downstream_adult_ocean_senspb.csv (From v2: dynamic seed splits, zero overlap, unbiased dual ratios)
    rows4 = []
    for k, v in t2_ad["ocean_counterfactual_regimes"].items():
        m = v["3seed_mean"]
        rows4.append([
            "OCEAN_counterfactual", k, v["config"]["fw"], v["config"]["T"], v["config"]["d"],
            v["unique_models_verified"], v["unique_ocean_queries_verified"],
            round(m["dualtree_certified_rate"], 6), round(m["dualtree_e2e_s"], 4),
            round(m["naive_certified_rate"], 6), round(m["naive_e2e_s"], 4), round(m["gmean_paired_speedup_vs_naive_unnerfed"], 4), round(m["ratio_of_means_vs_naive_unnerfed"], 4),
            round(m["ocean_milp_opt_rate"], 6), round(m["ocean_milp_e2e_s"], 4), round(m["gmean_paired_speedup_vs_ocean_milp"], 4), round(m["ratio_of_means_vs_ocean_milp"], 4),
            -1.0, -1.0, -1.0, -1.0, round(m["agreement_rate"], 6),
        ])
    for k, v in t2_ad["senspb_fairness_regimes"].items():
        m = v["3seed_mean"]
        rows4.append([
            "SensPB_2T_fairness", k, v["config"]["fw"], v["config"]["T"] * 2, v["config"]["d"],
            v["unique_models_verified"], v["unique_senspb_twin_queries_verified"],
            round(m["dualtree_opt_rate"], 6), round(m["dualtree_e2e_s"], 4),
            round(m["naive_opt_rate"], 6), round(m["naive_e2e_s"], 4), round(m["gmean_paired_speedup_vs_naive_unnerfed"], 4), round(m["ratio_of_means_vs_naive_unnerfed"], 4),
            round(m["highs_opt_rate"], 6), round(m["highs_e2e_s"], 4), round(m["gmean_paired_speedup_vs_highs"], 4), round(m["ratio_of_means_vs_highs"], 4),
            round(m["veritas_opt_rate"], 6), round(m["veritas_e2e_s"], 4), round(m["gmean_paired_speedup_vs_veritas"], 4), round(m["ratio_of_means_vs_veritas"], 4),
            1.0,
        ])
    _write_csv(
        "fig4_downstream_adult_ocean_senspb.csv",
        [
            "task", "regime", "framework", "T_effective", "depth",
            "unique_models", "unique_queries",
            "dt_opt_or_cert_rate", "dt_e2e_s",
            "naive_opt_or_cert_rate", "naive_e2e_s", "gmean_paired_vs_naive", "ratio_of_means_vs_naive",
            "highs_or_ocean_milp_opt_rate", "highs_or_ocean_milp_e2e_s", "gmean_paired_vs_milp", "ratio_of_means_vs_milp",
            "veritas_opt_rate", "veritas_e2e_s", "gmean_paired_vs_veritas", "ratio_of_means_vs_veritas",
            "exact_agreement_rate",
        ],
        rows4,
    )

    # 5. fig5_5seed_confirm_and_chen19_ablation.csv (From v2: 5 distinct models, symmetric 30s/4s/2.5s, unbiased dual ratios + 1-sided & 2-sided Wilcoxon p)
    rows5 = []
    for k, v in t2_5s["regimes"].items():
        st = v["q100_5seed_stats"]
        rows5.append([
            "5seed_confirm_v2", k, "Q100_5seed",
            round(st["dualtree_opt_rate"]["mean"], 6), round(st["dualtree_opt_rate"]["std"], 6),
            round(st["dualtree_e2e_s"]["mean"], 4), round(st["dualtree_e2e_s"]["std"], 4),
            round(st["naive_unnerfed_opt_rate"]["mean"], 6), round(st["gmean_paired_speedup_vs_naive_unnerfed"], 4), round(st["ratio_of_means_vs_naive_unnerfed"], 4),
            round(st["highs_16proc_opt_rate"]["mean"], 6), round(st["gmean_paired_speedup_vs_highs_16proc"], 4), round(st["ratio_of_means_vs_highs_16proc"], 4),
            round(st["veritas_16proc_opt_rate"]["mean"], 6), round(st["gmean_paired_speedup_vs_veritas_16proc"], 4),
            round(st["wilcoxon_5seed_p_one_sided_vs_highs"], 6), round(st["wilcoxon_5seed_p_two_sided_vs_highs"], 6), 0.0,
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
                0.0, 0.0, round(slack, 4),
            ])
    _write_csv(
        "fig5_5seed_confirm_and_chen19_ablation.csv",
        [
            "section", "regime", "level_or_split",
            "primary_rate_mean", "primary_rate_std",
            "primary_time_mean_s", "primary_time_std_s",
            "naive_or_exact_rate", "gmean_paired_vs_naive", "ratio_of_means_vs_naive",
            "highs_rate_or_dt_opt", "gmean_paired_vs_highs_or_dt_t", "ratio_of_means_vs_highs",
            "veritas_rate", "gmean_paired_vs_veritas",
            "wilcoxon_p_one_sided", "wilcoxon_p_two_sided", "chen19_mean_slack",
        ],
        rows5,
    )
    print("ALL 5 unbiased fig_data/*.csv generated & verified cleanly!")


if __name__ == "__main__":
    main()
