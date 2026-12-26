# Numbers Traceability Ledger (`DualTree-GPU` ICML 2027 Manuscript)

All 12 manuscript tables (Tables 1--3 in Main Body; Tables 4--12 in Appendix) and all 5 vector figures (`figures/fig1_mechanism_and_5seed.pdf` through `figures/fig5_chen19_wall.pdf`) are derived strictly from the frozen Gate 2 Round 2 baseline (`01c8127a7794e3d0150609b3029185c60de92800`), with zero bytes modified in any frozen JSON, CSV, `checks.json`, `scope.json`, or `novelty_audit_log.json`.

## Table-to-Raw-Source Mapping (Programmatically Asserted by `verify_tables.py`)

| Table | Label | Raw Frozen Source File(s) |
|---|---|---|
| Table 1 (Main) | `tab:5seed_confirm` | `results/tier2_5seed_confirm_v2.json` |
| Table 2 (Main) | `tab:scaling_rf` | `tier2_scaling_and_rf.json` (`fig_data/fig2_scaling_higgs_and_rf_w2.csv`) |
| Table 3 (Main) | `tab:vision_downstream` | `results/tier2_multiclass_vision_v2.json`, `fig_data/fig3_multiclass_vision_mnist_fmnist.csv`, `results/tier2_downstream_adult_v2.json` |
| Table 4 (App. B) | `tab:stage0a_full` | `stage0a_dualtree_results.json`, `stage0a_gate1_rework.json`, `fig_data/fig1_main_frontier_q100_e2e.csv` |
| Table 5 (App. B) | `tab:stage0a_n1` | `stage0a_gate1_rework.json`, `stage0a_dualtree_results.json` |
| Table 6 (App. B) | `tab:w2_rework` | `stage0a_gate1_rework.json` (`a3b_multiword_w_ge_2_regimes`) |
| Table 7 (App. C) | `tab:pdhg_20k` | `stage0a_gate1_rework.json` (`a2_gpu_pdhg_upgraded_regimes`) |
| Table 8 (App. C) | `tab:chen19_full` | `stage0a_gate1_rework.json` (`a3a_chen19_cpp_regimes`) |
| Table 9 (App. C) | `tab:p0_ablations` | `part0_dualtree_checks.json` (strictly paired `n=4` queries + `theorem1b_root_gap_audit`) |
| Table 10 (App. D) | `tab:5seed_per_seed` | `results/tier2_5seed_confirm_v2.json` (`q100_per_seed`) |
| Table 11 (App. D) | `tab:a100_parity` | `stage0a_a100_fp64_parity.json` |
| Table 12 (App. D) | `tab:soundness_ledger` | Cumulative audit across all 11 frozen JSONs (`24,786` queries, `0` violations, `5.983` GPUh) |

## Single-Rounding & Unit Precision Notes (G41-3)
- `higgs_rf_T200_d8_eps0p04` `Q=100` paired geometric-mean speedup vs. NaiveBnB-GPU is raw `5.874958565036595`, which single-rounds to **`5.87x`** in Table 2 (avoiding double-rounding `5.874958 -> 5.8750 -> 5.88`).
- `spambase_rf_T200_d8_eps0p05` peak VRAM is raw `15187.141 MiB`, reported accurately as **`15,187 MiB (14.83 GiB)`** (`15187.14 / 1024 = 14.831 GiB`).
- All speedup ratios across Tables 1--4 report unbiased dual ratios (`gmean(all_paired_ratios)` alongside `gmean(ratio_of_means)`) computed directly from raw per-seed runtimes; legacy `gmean(mean_of_ratios)` prose figures (`9.01x`, `27.70x`, `43.56x`, `39.95x`) are strictly excluded and programmatically banned by `verify_tables.py`.
- All 6 Suite 3 Vision `Veritas-16p` rows in Table 3 are populated exclusively from byte-verified `fig_data/fig3_multiclass_vision_mnist_fmnist.csv` and raw `results/tier2_multiclass_vision_v2.json`.
