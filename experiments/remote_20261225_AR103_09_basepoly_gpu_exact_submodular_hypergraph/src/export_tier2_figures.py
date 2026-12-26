"""
AR103-09 (BasePoly-GPU) — Tier-2 / Confirm Structured Figure Data Exporter:
Reads frozen historical JSONs (read-only!) + tier2_4090_confirm.json + tier2_a100_scaling.json
and exports 5 clean, publication-ready structured CSV + JSON datasets to results/fig_data/:
  - fig1_kernel_throughput_exactness.{csv,json}
  - fig2_7graph_5seed_phase_diagram.{csv,json}
  - fig3_a100_vs_4090_fp32ws_and_dsfm300s.{csv,json}
  - fig4_cpu_multicore_and_vbk_cliff.{csv,json}
  - fig5_extended_lambda_clustering_boundaries.{csv,json}
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if os.path.isdir(os.path.join(_REPO_ROOT, "experiments", "common")):
    sys.path.insert(0, os.path.join(_REPO_ROOT, "experiments", "common"))
try:
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    exp_dir = Path(__file__).resolve().parent.parent
    res_dir = exp_dir / "results"
    fig_dir = res_dir / "fig_data"
    fig_dir.mkdir(parents=True, exist_ok=True)

    s1 = json.loads((res_dir / "stage0b_step1.json").read_text())
    s2 = json.loads((res_dir / "stage0b_step2.json").read_text())
    rw = json.loads((res_dir / "stage0b_gate1_rework.json").read_text())
    p1m = json.loads((res_dir / "part1_main.json").read_text())
    p1p = json.loads((res_dir / "part1_patch.json").read_text())
    t2_4090 = json.loads((res_dir / "tier2_4090_confirm.json").read_text())
    t2_a100 = json.loads((res_dir / "tier2_a100_scaling.json").read_text())

    # ------------------------------------------------------------------
    # Fig 1: 5-Tier Merge-Hull Kernel Throughput & FP64 Exactness
    # ------------------------------------------------------------------
    f1_rows = []
    for kname, kv in s2["exclusive_gate1a_kernel_bench"].items():
        f1_rows.append({
            "workload": kname,
            "R": kv["R"],
            "nnz": kv["nnz"],
            "k_max": kv["k_max"],
            "csr_p1_f64_ms": kv["csr_v2_p1_f64_ms"],
            "lb_ti_p1_f64_ms": kv["lb_torchisotonic_f64"]["p1_sort_iso_ms"],
            "speedup_p1_f64": kv["speedup_p1_f64_vs_lb_ti"],
            "csr_p1_f32_ms": kv["csr_v2_p1_f32_ms"],
            "lb_ti_p1_f32_exact_ms": kv["lb_torchisotonic_f32_exact"]["p1_sort_iso_ms"],
            "speedup_p1_f32_exact": kv["speedup_p1_f32_vs_lb_ti_exact"],
            "csr_p2_newton_f64_ms": kv["csr_v2_p2_newton_f64_ms"],
            "lb_ti_p2_ss_ms": kv["lb_torchisotonic_f64"]["p2_singlesort_newton5_ms"],
            "lb_ti_p2_ms_ms": kv["lb_torchisotonic_f64"]["p2_multisort_newton5_ms"],
            "speedup_p2_ss": kv["speedup_p2_f64_vs_lb_ti_singlesort_newton5"],
            "speedup_p2_ms": kv["speedup_p2_f64_vs_lb_ti_multisort_newton5"],
        })
    _write_csv(fig_dir / "fig1_kernel_throughput_exactness.csv", f1_rows)
    _write_json(fig_dir / "fig1_kernel_throughput_exactness.json", {
        "throughput_vs_lb_torchisotonic": f1_rows,
        "exactness_5tier_fp64_vs_cpu": s1["exactness_5tier"],
    })

    # ------------------------------------------------------------------
    # Fig 2: 7 Real Hypergraphs + G1 x 5 Holdout Seeds Equal-Kernel Phase Diagram
    # ------------------------------------------------------------------
    f2_rows = []
    for dname, dv in t2_4090["section_b2_7graphs_5seeds"]["datasets"].items():
        st = dv["stats"]
        for pname, adict in dv["aggregate_5seed"].items():
            for aname, av in adict.items():
                f2_rows.append({
                    "dataset": dname,
                    "N": st["N"],
                    "R": st["R"],
                    "nnz": st["nnz"],
                    "k_max": st["k_max"],
                    "degree_skew": st["d_max_over_d_mean"],
                    "workload": pname,
                    "solver": aname,
                    "conv_5seeds": av["conv"],
                    "n_conv": av["n_conv"],
                    "wall_mean_s": av["wall_mean"],
                    "wall_std_s": av["wall_std"],
                    "t_1e6_mean_s": av["t_1e6_mean"],
                    "ms_per_iter_mean": av["ms_per_iter_mean"],
                    "rel_gap_mean": av["rel_gap_mean"],
                })
    _write_csv(fig_dir / "fig2_7graph_5seed_phase_diagram.csv", f2_rows)
    _write_json(fig_dir / "fig2_7graph_5seed_phase_diagram.json", {
        "seeds": t2_4090["section_b2_7graphs_5seeds"]["seeds"],
        "new_7th_dataset_meta": t2_4090["section_b2_7graphs_5seeds"]["new_7th_dataset_meta"],
        "rows": f2_rows,
    })

    # ------------------------------------------------------------------
    # Fig 3: RTX 4090 (1:64) vs A100 (1:2) Scaling + FP32-WS->FP64 + 300s Discrete DSFM
    # ------------------------------------------------------------------
    f3_rows = []
    b1_4090 = t2_4090["section_b1_4090_fp32_warmstart"]["datasets"]
    b1_a100 = t2_a100["datasets"]
    for dname in b1_4090:
        d4 = b1_4090[dname]
        da = b1_a100.get(dname, {})
        for pname, w4 in d4["workloads"].items():
            wa = da.get("workloads", {}).get(pname, {})
            sol = w4["solver"]
            a100_key = "Inc_rHPDHG_a0.0_f64" if sol == "inc_rhpdhg" else "OverRelaxed_ADMM_1.5_Fused_f64"
            a_f64 = wa.get(a100_key, {})
            a_ws = wa.get("fp32_ws_fp64_polish", {})
            f3_rows.append({
                "dataset": dname,
                "nnz": d4["nnz"],
                "k_max": d4["k_max"],
                "workload": pname,
                "solver": sol,
                "rtx4090_pure_f64_s": w4["pure_f64"]["time_s"],
                "rtx4090_pure_f64_gap": w4["pure_f64"]["best_rel_gap"],
                "rtx4090_ws32_f64_s": w4["fp32_ws_fp64_polish"]["total_time_s"],
                "rtx4090_ws32_f64_gap": w4["fp32_ws_fp64_polish"]["best_rel_gap"],
                "rtx4090_ws_speedup": w4["warmstart_speedup_x"],
                "a100_pure_f64_s": a_f64.get("time_s"),
                "a100_pure_f64_gap": a_f64.get("best_rel_gap"),
                "a100_ws32_f64_s": a_ws.get("total_time_s"),
                "a100_ws32_f64_gap": a_ws.get("best_rel_gap"),
                "a100_ws_speedup": wa.get("warmstart_speedup_x"),
                "a100_vs_4090_f64_speedup": (w4["pure_f64"]["time_s"] / a_f64["time_s"]) if a_f64.get("time_s") else None,
            })
    _write_csv(fig_dir / "fig3_a100_vs_4090_fp32ws_and_dsfm300s.csv", f3_rows)
    _write_json(fig_dir / "fig3_a100_vs_4090_fp32ws_and_dsfm300s.json", {
        "hardware_comparison_rows": f3_rows,
        "amazon_reviews_3seed_a100": t2_a100.get("amazon_reviews_3seed_a100", {}),
        "amazon_reviews_discrete_dsfm_300s_a100": t2_a100.get("amazon_reviews_discrete_dsfm_300s", {}),
        "amazon_reviews_discrete_dsfm_90s_4090": rw["section_a1_fused_admm_and_amz90"]["amazon_reviews_90s"]["Discrete_DSFM_90s"],
    })

    # ------------------------------------------------------------------
    # Fig 4: 32-Thread Parallel CPU + 1-Thread Seq-RCDM & VBK+Dinic Cliff
    # ------------------------------------------------------------------
    f4_rows = []
    for dname, dv in t2_4090["section_b3_multicore_cpu"]["datasets"].items():
        for pname, pv in dv["problems"].items():
            c32 = pv["cpu_par32_inc_pdhg"]
            c1 = pv["cpu_seq_rcdm_1t"]
            gi = pv["gpu_inc_rhpdhg_a0"]
            ga = pv["gpu_admm_1.5_fused"]
            f4_rows.append({
                "dataset": dname,
                "nnz": dv["nnz"],
                "workload": pname,
                "cpu_32t_s": c32["cpu_solve_s"],
                "cpu_32t_iters": c32["iters"],
                "cpu_32t_conv": c32["converged"],
                "cpu_1t_s": c1["cpu_solve_s"] if c1 else None,
                "cpu_1t_conv": c1["converged"] if c1 else None,
                "gpu_inc0_s": gi["time_s"],
                "gpu_fused_admm_s": ga["time_s"],
                "speedup_gpu_best_vs_cpu32t": pv["speedup_gpu_best_vs_cpu_par32"],
                "speedup_gpu_best_vs_cpu1t": pv["speedup_gpu_best_vs_cpu_seq1t"],
            })
    _write_csv(fig_dir / "fig4_cpu_multicore_and_vbk_cliff.csv", f4_rows)
    _write_json(fig_dir / "fig4_cpu_multicore_and_vbk_cliff.json", {
        "cpu_model": t2_4090["section_b3_multicore_cpu"]["cpu_model"],
        "scaling_1t_vs_32t_check": t2_4090["section_b3_multicore_cpu"]["scaling_1t_vs_32t_check"],
        "cpu_vs_gpu_rows": f4_rows,
        "vbk_scale1e8_parity": s1["vbk_scale1e8_parity"],
    })

    # ------------------------------------------------------------------
    # Fig 5: Extended 11-Point Symmetric Lambda-Grid Clustering & SSL Negative Boundary
    # ------------------------------------------------------------------
    f5_rows = []
    b4 = t2_4090["section_b4_extended_lambda_clustering"]
    for dname, dv in b4["datasets"].items():
        for mname, ldict in dv["grid_summary"].items():
            for lam_str, lv in ldict.items():
                f5_rows.append({
                    "dataset": dname,
                    "n_queries": dv["n_queries"],
                    "method": mname,
                    "lambda": float(lam_str),
                    "mean_phi_aon": lv["mean_phi_aon"],
                    "mean_phi_sub": lv["mean_phi_sub"],
                    "mean_f1_at_aon": lv["mean_f1_at_aon"],
                    "mean_f1_at_sub": lv["mean_f1_at_sub"],
                    "max_gap": lv["max_gap"],
                })
    _write_csv(fig_dir / "fig5_extended_lambda_clustering_boundaries.csv", f5_rows)
    _write_json(fig_dir / "fig5_extended_lambda_clustering_boundaries.json", {
        "lam_grid": b4["lam_grid"],
        "paired_stats": {d: dv["paired_stats"] for d, dv in b4["datasets"].items()},
        "grid_rows": f5_rows,
        "walmart_ssl_negative_boundary": {
            "basepoly_p2_sqrt_acc": p1m["part1f_downstream_ml_applications"]["walmart_trips_ssl_3seeds"]["mean_basepoly_p2_acc"],
            "basepoly_p2_sqrt_f1": p1m["part1f_downstream_ml_applications"]["walmart_trips_ssl_3seeds"]["mean_basepoly_p2_macro_f1"],
            "basepoly_p2_unit_norm_acc": p1p["patch4_vbk_fixed_and_ssl_norm"]["ssl_normalized_walmart"]["unit_cut_1_over_k"]["mean_acc"],
            "basepoly_p2_unit_norm_f1": p1p["patch4_vbk_fixed_and_ssl_norm"]["ssl_normalized_walmart"]["unit_cut_1_over_k"]["mean_macro_f1"],
            "clique_lap_acc": p1m["part1f_downstream_ml_applications"]["walmart_trips_ssl_3seeds"]["mean_clique_lap_acc"],
            "clique_lap_f1": p1m["part1f_downstream_ml_applications"]["walmart_trips_ssl_3seeds"]["mean_clique_lap_macro_f1"],
        },
    })
    print(f"EXPORTED 5 FIGURE DATASETS (CSV + JSON) TO {fig_dir}")


if __name__ == "__main__":
    main()
