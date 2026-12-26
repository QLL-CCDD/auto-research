# Numbers & Claim Traceability Ledger (`Exact-KFS-Cholesky`, ICML 2027)

- **Frozen Evidence Baseline**: `e1add38a81d2cd4d02f9df08af44685d461106b5` (all frozen `results/*.json`, `results/fig_data/*.csv`, `checks.json`, `scope.json`, `novelty_audit_log.json` are 0-byte unmodified).
- **Automated Single-Rounding Verifier**: `paper/verify_tables.py` parses all 9 LaTeX `tabular` environments (`Tables 1–3` in main text, `Tables 4–9` in Appendix) and asserts **696 numeric cells** directly against raw frozen JSON/CSV floats with zero double-rounding (`0` mismatches).
- **Zero-Hardcode Vector Figures**: `paper/make_figures.py` reads exclusively from `results/fig_data/*.csv` and `results/*.json`, runs `tier1_harness.check_matplotlib_legend_occlusion(fig)` (`0` occluded points across all 4 figures), and applies the mandatory `t_update=1` metadata correction to the 5 appended `Holdout5s_*` first-order/Diag-AGF rows of `fig2_mnist_k64_speed_accuracy_pareto.csv` in plotting/table code without modifying the frozen CSV.

---

## 1. Main-Text Tables & Figures -> Frozen Evidence Sources

| Manuscript Element | Frozen Source File(s) | Exact JSON / CSV Keys | Verification & Guardrails |
|---|---|---|---|
| **Table 1** (`tab:holdout`, 8 disjoint holdout suites) | `results/tier2_confirm_summary.json`, `results/fig_data/fig1_holdout_core_moat_summary.csv` | `holdout_g5_confirm.<suite>.arms.<arm>.{test_nll_mean, test_nll_ci95_half}`; `fig1.csv::{delta_kfs_minus_arm, delta_ci95_half, paired_t_stat, kfs_wins_over_paired}` | `mnist14_cont_d196` uses strictly paired 4-seed delta `-14.6744 ± 1.4958` (`t=-31.22, p=7.22e-5`), never unpaired `-14.6953`. Explicit `$n=4$` disclosure (`[201..204]`, 0 NaNs) for budget-capped arms; 20-ep holdout vs 30-ep dev AdamW (`222.97`) disclosed. |
| **Table 2** (`tab:pareto`, MNIST `K=64` Pareto) | `results/fig_data/fig2_mnist_k64_speed_accuracy_pareto.csv` | All 9 rows by `arm`; `n_seeds, wall_s_mean, test_nll_mean, test_bpd_mean, nan_count` | All first-order & `Diag-AGF` rows corrected to `t_update=1` (overriding frozen CSV typo `5`). Explicit lower-edge `lr=1e-4` & pre-NaN checkpoint caveats on `EmpSOAP-Fixed`. |
| **Table 3** (`tab:boundaries`, 4 non-winning/trade-off regimes) | `results/tier2_confirm_summary.json`, `results/stage0b_summary.json`, `results/stage0c_summary.json` | `b2_boundary_closures.accidents_mechanistic_interventions`; `a2_veto1_and_cirkit.dna`; `tucker_capped_k16.plants`; `holdout_g5_confirm.{plants,baudio}_hclt_m1` | Covers all 4 mandatory non-winning/trade-off regimes: `accidents` (`27.30` vs `27.06/27.08`), `dna` (`79.73` vs `79.66`), Tucker TTN (`13.67` vs `13.46`), PyJuice Triton EM speed (`5.1–5.4s` vs `58.0–89.3s`). |
| **Figure 1** (`fig1_holdout_and_wallclock.pdf`) | `results/tier2_confirm_summary.json`, `results/fig_data/fig1_holdout_core_moat_summary.csv`, `results/fig_data/fig3_learning_curves_wallclock_mnist_fashion.csv` | Panel (a): 8 paired holdout deltas; Panels (b)-(c): epoch 1..12 wall-clock curves (`wall_s_mean`, `test_nll_mean ± test_nll_std`, `n=5`) | Highlights `~3.9x` time-to-NLL (`7.88s` ep2 `119.73` vs `Muon*` `30.68s` ep12 `120.79`) and symmetric FashionMNIST valid peak at ep 8–9 (`139.78` vs ep 12 `142.93`). |
| **Figure 2** (`fig4_microscope_and_fp32_stress.pdf`) | `results/phase0_exact_microscope.json`, `results/step1a_k256_10k.json` | `pillar3_full_vs_block_fisher.<arm>.trace_every_10`; `result.{trace, full_test_nll, lm_rejects, steps_completed, fp32_vs_fp64_logZ_err}` | Confirms 1-pass JVP necessity and 10,000-step strict-FP32 zero-NaN stability (`67.4M` params, `107.1 ms/step`, `+0.0007` nat `logZ` err, `108.25` full test NLL). |
| **Figure 3** (`fig2_pareto_and_roofline.pdf`) | `results/fig_data/fig2_mnist_k64_speed_accuracy_pareto.csv`, `results/phase0_exact_microscope.json` | Panel (a): Pareto frontier with `t_update=1` label fix; Panel (b): `pillar4_gpu_roofline.4a_tree_roofline` | Shows `8,488x` batched Cholesky vs `eigh` speedup at `D=784, K=64` (`0.63 ms` vs `5,351.62 ms`). |
| **Figure 4** (`fig3_sos_pyjuice_and_boundaries.pdf`) | `results/fig_data/fig4_sos_scaling_and_pyjuice_param_matched.csv`, `results/fig_data/fig5_accidents_damping_and_lr_interior_audit.csv`, `results/stage0b_summary.json`, `results/stage0c_summary.json`, `results/stage0c_r3_emp_muon_gate.json` | Panel (a): `plants_sos_holdout_5seeds`; Panel (b): `a3a_pyjuice_param_matched`; Panel (c): `accidents_mechanistic_intervention` + `stage0b_3seed_decomposition` | Plots all 4 `accidents` mechanistic interventions (`kappa(A)` vs test NLL) and 6-UCI parameter-matched PyJuice parity (`5/6` wins, honest `accidents` loss). |

---

## 2. Appendix Tables -> Frozen Evidence Sources

| Appendix Table | Frozen Source File(s) | Coverage |
|---|---|---|
| **Table 4** (`tab:app_exactness`) | `results/phase0_exact_microscope.json :: pillar1_exact_fp64` | All 7 FP64 exactness pillars + explicit notes on `1b_dag_r_nonzero` (`1.0737e-12` vs `1e-12`) and `1c_sos_pc_M1` (`-6.9151e-14` vs `-1e-14`). |
| **Table 5** (`tab:app_roofline`) | `results/phase0_exact_microscope.json :: pillar4_gpu_roofline` | Full 9-row tree Cholesky vs `eigh` roofline + 4-row Tucker `O(K^4)` vs `O(K^6)` roofline. |
| **Table 6** (`tab:app_holdout_full`) | `results/tier2_confirm_summary.json :: holdout_g5_confirm` | All **37/37** holdout arm-suite rows (zero hidden arms), including valid NLL, test NLL ± 95% CI, wall-clock, paired delta, `t`-stat, seed wins, and `digits` `~18.8` nat valid-split offset note. |
| **Table 7** (`tab:app_pyjuice_uci`) | `results/stage0b_summary.json`, `results/stage0c_summary.json` | 6-dataset parameter-matched PyJuice parity + `nltcs` + `Uniform(0,1)` vs `OrthoInit` height-$H$ synergy (`+0.11` to `+5.68` nats). |
| **Table 8** (`tab:app_veto1`) | `results/stage0b_summary.json`, `results/stage0c_summary.json` | Complete 8-arm `plants`, 7-arm `dna`, and 8-row Tucker `K=16` (`plants` + `nltcs`) steelman matrices. |
| **Table 9** (`tab:app_sweeps`) | `results/tier2_confirm_summary.json`, `results/stage0c_r3_emp_muon_gate.json`, `results/fig_data/fig5_accidents_damping_and_lr_interior_audit.csv` | All 4 `accidents` mechanistic interventions + 3 reference baselines + all 12 full-epoch LR interior audit sweeps. |

---

## 3. Gate 2 `checks.json` `scope_boundary` 6/6 Compliance Map

1. **Four non-winning / trade-off regimes**: Abstract, §1, §4.4 (`Table 3`, `Figure 4b–c`), §5 Conclusion, Appendix Tables 7–9.
2. **Holdout `n=4` cutoffs & `mnist14` paired `-14.6744` delta**: `Table 1` & caption, `Figure 1a` & caption, Appendix `Table 6` & caption (`-14.6953` asserted absent by `verify_tables.py`).
3. **Two `EmpSOAP_Fixed` lower-edge LRs & pre-NaN checkpoints**: `Table 2` & caption, §4.3, Appendix `Table 9` caption.
4. **Fig 2 CSV `t_update=1` metadata correction**: Implemented in `paper/make_figures.py` and `Table 2` (`t_upd=1` asserted by `verify_tables.py`) with frozen CSV 0-byte untouched.
5. **`1.5x–2.0x` per-epoch cost vs `~3.9x` time-to-NLL, symmetric `valid_nll` early stopping, & theoretical scope**: §1 Scope boundary, `Figure 1b–c`, §4.3, §5 Conclusion, Appendix B.
6. **FP64 threshold audit notes & `digits` `~18.8` nat valid-split offset**: §4.1, §4.2, Appendix B, `Table 4` caption, `Table 6` caption.
