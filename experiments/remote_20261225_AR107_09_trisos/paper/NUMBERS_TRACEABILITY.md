# TriSOS-Dual (AR107-09) — Complete Manuscript Numbers Traceability Audit (G13 & G41-3)

- **Locked Evidence Commit**: `fdc7a166fa92ca48c1bbff6ab53fe8d8a765158c` (experimental commit `ab94624513957ae5c2ab5867c4c448a33c66e39f`)
- **Parsed LaTeX Tables Verified**: **14 / 14** (`Tables 1–3` main body + `Tables B.1–F.2` appendix, incl. programmatic Container Audit `Table C.1`)
- **Individual Numeric Cells Single-Rounding Verified**: **592** (`0` mismatches; Table F.1 `(3-seed)` rows verified directly against `stage0b_baselines_and_3seed.json :: part2_3seed_main_table.fam3`)
- **Citation Audit (G21/G36)**: `38` BibTeX entries in `references.bib`, 100% verified against official `export.arxiv.org` API and CrossRef/venue records; **`0` `arXiv:2612.*` references**.
- **Vector Figures Audit (G41-2)**: All 3 publication figures (`fig1_memory_scaling_crossover.pdf`, `fig2_ablations_and_rankwall.pdf`, `fig3_lanczos_and_bqp_frontier.pdf`) generated strictly from locked `fig_data/*.csv` and `results/*.json` via `build_figures.py` with `check_matplotlib_legend_occlusion` = `0` occluded points.

## Complete Cell-by-Cell Traceability Ledger

| Table | Field | Printed in `main.tex` | Raw Source Float | Frozen Source File | Exact Key Path |
|---|---|---:|---:|---|---|
| Table 1 (Panel A) | `n=15 TriSOS solve_s` | `2.37` | `2.36874336749` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=15.trisos_time_s` |
| Table 1 (Panel A) | `n=15 SCS solve_s` | `1.21` | `1.20853432361` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=15.scs_solve_s` |
| Table 1 (Panel A) | `n=15 SCS build_s` | `+0.00` | `0.00416186265647` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=15.scs_build_s` |
| Table 1 (Panel A) | `n=15 solve ratio` | `0.51` | `0.510200615312` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=15.speedup_trisos_vs_scs_solve_x` |
| Table 1 (Panel A) | `n=15 total ratio` | `0.51` | `0.511957607105` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=15.scs_total_s/trisos_time_s` |
| Table 1 (Panel A) | `n=15 |Delta|` | `2.90e-6` | `2.90263732605e-06` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=15.abs_err_vs_scs` |
| Table 1 (Panel A) | `n=20 TriSOS solve_s` | `3.29` | `3.28809024952` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=20.trisos_time_s` |
| Table 1 (Panel A) | `n=20 SCS solve_s` | `5.68` | `5.67894774675` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=20.scs_solve_s` |
| Table 1 (Panel A) | `n=20 SCS build_s` | `+0.01` | `0.00598192960024` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=20.scs_build_s` |
| Table 1 (Panel A) | `n=20 solve ratio` | `1.73` | `1.72712648249` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=20.speedup_trisos_vs_scs_solve_x` |
| Table 1 (Panel A) | `n=20 total ratio` | `1.73` | `1.7289457542` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=20.scs_total_s/trisos_time_s` |
| Table 1 (Panel A) | `n=20 |Delta|` | `1.52e-9` | `1.52084367322e-09` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=20.abs_err_vs_scs` |
| Table 1 (Panel A) | `n=30 TriSOS solve_s` | `9.52` | `9.51951983385` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=30.trisos_time_s` |
| Table 1 (Panel A) | `n=30 SCS solve_s` | `49.02` | `49.021953606` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=30.scs_solve_s` |
| Table 1 (Panel A) | `n=30 SCS build_s` | `+0.07` | `0.071723273024` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=30.scs_build_s` |
| Table 1 (Panel A) | `n=30 solve ratio` | `5.15` | `5.1496246094` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=30.speedup_trisos_vs_scs_solve_x` |
| Table 1 (Panel A) | `n=30 total ratio` | `5.16` | `5.15715894666` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=30.scs_total_s/trisos_time_s` |
| Table 1 (Panel A) | `n=30 |Delta|` | `8.13e-6` | `8.12549449525e-06` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=30.abs_err_vs_scs` |
| Table 1 (Panel A) | `n=40 TriSOS solve_s` | `4.11` | `4.10838292912` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=40.trisos_time_s` |
| Table 1 (Panel A) | `n=40 SCS solve_s` | `91.23` | `91.2349440819` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=40.scs_solve_s` |
| Table 1 (Panel A) | `n=40 SCS build_s` | `+0.11` | `0.112936944701` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=40.scs_build_s` |
| Table 1 (Panel A) | `n=40 solve ratio` | `22.2` | `22.2070205373` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=40.speedup_trisos_vs_scs_solve_x` |
| Table 1 (Panel A) | `n=40 total ratio` | `22.2` | `22.2345099283` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=40.scs_total_s/trisos_time_s` |
| Table 1 (Panel A) | `n=40 |Delta|` | `4.03` | `4.03341352962` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=40.abs_err_vs_scs` |
| Table 1 (Panel A) | `n=60 TriSOS solve_s` | `9.45` | `9.44765139651` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=60.trisos_time_s` |
| Table 1 (Panel A) | `n=60 SCS solve_s` | `99.37` | `99.3671506159` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=60.scs_solve_s` |
| Table 1 (Panel A) | `n=60 SCS build_s` | `+0.68` | `0.682040313259` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=60.scs_build_s` |
| Table 1 (Panel A) | `n=60 solve ratio` | `10.5` | `10.5176563408` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=60.speedup_trisos_vs_scs_solve_x` |
| Table 1 (Panel A) | `n=60 total ratio` | `10.6` | `10.5898478606` | `tier2_block1_external_e2e.json` | `b1a_bit_identical_scs.n=60.scs_total_s/trisos_time_s` |
| Table 1 (Panel B) | `n=60 TriSOS op_ms` | `0.45` | `0.45363202095` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=60.trisos_pair_ms` |
| Table 1 (Panel B) | `n=60 E1-V2 op_ms` | `0.21` | `0.206233602762` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=60.v2_pair_ms` |
| Table 1 (Panel B) | `n=60 TriSOS E2E s` | `6.46` | `6.45688030683` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=60.trisos_e2e_solve_s` |
| Table 1 (Panel B) | `n=60 E1-V2 E2E s` | `5.11` | `5.10815441608` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=60.v2_e2e_solve_s` |
| Table 1 (Panel B) | `n=60 E1-V2 build s` | `+0.21` | `0.211334233172` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=60.v2_build_s` |
| Table 1 (Panel B) | `n=60 solve ratio` | `0.79` | `0.791118028111` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=60.e2e_solve_speedup_x` |
| Table 1 (Panel B) | `n=60 total ratio` | `0.82` | `0.823848111856` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=60.e2e_total_speedup_x` |
| Table 1 (Panel B) | `n=60 TriSOS VRAM` | `0.05` | `0.0466523170471` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=60.trisos_peak_vram_gib` |
| Table 1 (Panel B) | `n=60 E1-V2 VRAM` | `0.13` | `0.133448123932` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=60.v2_steady_peak_vram_gib` |
| Table 1 (Panel B) | `n=60 VRAM ratio` | `2.86` | `2.86048223065` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=60.vram_steady_ratio_v2_over_trisos_x` |
| Table 1 (Panel B) | `n=100 TriSOS op_ms` | `1.73` | `1.73281280994` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=100.trisos_pair_ms` |
| Table 1 (Panel B) | `n=100 E1-V2 op_ms` | `1.86` | `1.85989117622` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=100.v2_pair_ms` |
| Table 1 (Panel B) | `n=100 TriSOS E2E s` | `8.60` | `8.59552382585` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=100.trisos_e2e_solve_s` |
| Table 1 (Panel B) | `n=100 E1-V2 E2E s` | `8.74` | `8.74283773731` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=100.v2_e2e_solve_s` |
| Table 1 (Panel B) | `n=100 E1-V2 build s` | `+0.32` | `0.315801248886` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=100.v2_build_s` |
| Table 1 (Panel B) | `n=100 solve ratio` | `1.02` | `1.0171384449` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=100.e2e_solve_speedup_x` |
| Table 1 (Panel B) | `n=100 total ratio` | `1.05` | `1.05387864309` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=100.e2e_total_speedup_x` |
| Table 1 (Panel B) | `n=100 TriSOS VRAM` | `0.29` | `0.292875766754` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=100.trisos_peak_vram_gib` |
| Table 1 (Panel B) | `n=100 E1-V2 VRAM` | `0.88` | `0.881516456604` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=100.v2_steady_peak_vram_gib` |
| Table 1 (Panel B) | `n=100 VRAM ratio` | `3.01` | `3.00986478456` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=100.vram_steady_ratio_v2_over_trisos_x` |
| Table 1 (Panel B) | `n=150 TriSOS op_ms` | `8.21` | `8.210227108` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=150.trisos_pair_ms` |
| Table 1 (Panel B) | `n=150 E1-V2 op_ms` | `4.91` | `4.90864639282` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=150.v2_pair_ms` |
| Table 1 (Panel B) | `n=150 TriSOS E2E s` | `20.39` | `20.3864082349` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=150.trisos_e2e_solve_s` |
| Table 1 (Panel B) | `n=150 E1-V2 E2E s` | `16.67` | `16.6661413321` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=150.v2_e2e_solve_s` |
| Table 1 (Panel B) | `n=150 E1-V2 build s` | `+1.03` | `1.02676696051` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=150.v2_build_s` |
| Table 1 (Panel B) | `n=150 solve ratio` | `0.82` | `0.817512390611` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=150.e2e_solve_speedup_x` |
| Table 1 (Panel B) | `n=150 total ratio` | `0.87` | `0.867877660877` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=150.e2e_total_speedup_x` |
| Table 1 (Panel B) | `n=150 TriSOS VRAM` | `1.23` | `1.22621202469` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=150.trisos_peak_vram_gib` |
| Table 1 (Panel B) | `n=150 E1-V2 VRAM` | `4.18` | `4.17925930023` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=150.v2_steady_peak_vram_gib` |
| Table 1 (Panel B) | `n=150 VRAM ratio` | `3.41` | `3.40826807769` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=150.vram_steady_ratio_v2_over_trisos_x` |
| Table 1 (Panel B) | `n=200 TriSOS op_ms` | `13.35` | `13.3529602051` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=200.trisos_pair_ms` |
| Table 1 (Panel B) | `n=200 E1-V2 op_ms` | `15.42` | `15.417036438` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=200.v2_pair_ms` |
| Table 1 (Panel B) | `n=200 TriSOS E2E s` | `38.82` | `38.8193941843` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=200.trisos_e2e_solve_s` |
| Table 1 (Panel B) | `n=200 E1-V2 E2E s` | `41.81` | `41.8105062768` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=200.v2_e2e_solve_s` |
| Table 1 (Panel B) | `n=200 E1-V2 build s` | `+1.97` | `1.96911344491` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=200.v2_build_s` |
| Table 1 (Panel B) | `n=200 solve ratio` | `1.08` | `1.0770520034` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=200.e2e_solve_speedup_x` |
| Table 1 (Panel B) | `n=200 total ratio` | `1.13` | `1.12777699502` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=200.e2e_total_speedup_x` |
| Table 1 (Panel B) | `n=200 TriSOS VRAM` | `2.98` | `2.97536993027` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=200.trisos_peak_vram_gib` |
| Table 1 (Panel B) | `n=200 E1-V2 VRAM` | `12.42` | `12.4231309891` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=200.v2_steady_peak_vram_gib` |
| Table 1 (Panel B) | `n=200 VRAM ratio` | `4.18` | `4.17532316325` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=200.vram_steady_ratio_v2_over_trisos_x` |
| Table 1 (Panel B) | `n=250 TriSOS op_ms` | `22.81` | `22.8107269287` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=250.trisos_pair_ms` |
| Table 1 (Panel B) | `n=250 E1-V2 op_ms` | `43.33` | `43.327180481` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=250.v2_pair_ms` |
| Table 1 (Panel B) | `n=250 TriSOS E2E s` | `63.42` | `63.4153655414` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=250.trisos_e2e_solve_s` |
| Table 1 (Panel B) | `n=250 E1-V2 E2E s` | `84.64` | `84.6417668462` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=250.v2_e2e_solve_s` |
| Table 1 (Panel B) | `n=250 E1-V2 build s` | `+3.78` | `3.77539872099` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=250.v2_build_s` |
| Table 1 (Panel B) | `n=250 solve ratio` | `1.33` | `1.33472016007` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=250.e2e_solve_speedup_x` |
| Table 1 (Panel B) | `n=250 total ratio` | `1.39` | `1.3942546071` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=250.e2e_total_speedup_x` |
| Table 1 (Panel B) | `n=250 TriSOS VRAM` | `6.67` | `6.67371177673` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=250.trisos_peak_vram_gib` |
| Table 1 (Panel B) | `n=250 E1-V2 VRAM` | `30.21` | `30.2098526955` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=250.v2_steady_peak_vram_gib` |
| Table 1 (Panel B) | `n=250 VRAM ratio` | `4.53` | `4.52669424544` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.by_dim.n=250.vram_steady_ratio_v2_over_trisos_x` |
| Table 1 (Panel B) | `n=300 TriSOS E2E s` | `160.4` | `160.353967566` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n300.summary.time_s_mean` |
| Table 1 (Panel B) | `n=300 TriSOS VRAM` | `13.32` | `13.3225772858` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n300.summary.peak_vram_gb_mean` |
| Table 1 (Panel B) | `n=300 E1-V2 steady ledger` | `59.67` | `59.67` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=300.steady_e2e_gib` |
| Table 1 (Panel B) | `n=300 E1-V2 build ledger` | `54.49` | `54.49` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=300.build_peak_with_p_winv_gib` |
| Table 1 (Panel B) | `n=300 VRAM ratio` | `4.48` | `4.47886311485` | `tier2_block4_fairness_patch.json` | `ledger_n300.steady/fam1_n300.vram` |
| Table 2 | `multi_spike_n120 time_mean` | `11.80` | `11.7991683707` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n120.summary.time_s_mean` |
| Table 2 | `multi_spike_n120 time_std` | `3.42` | `3.4215588882` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n120.summary.time_s_std` |
| Table 2 | `multi_spike_n120 gap_median` | `7.87e-7` | `7.86980861455e-07` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n120.per_seed.median(duality_gap)` |
| Table 2 | `multi_spike_n120 gap_mean` | `1.09e-6` | `1.09036650758e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n120.summary.duality_gap_mean` |
| Table 2 | `multi_spike_n120 gap_max` | `3.37e-6` | `3.36640982276e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n120.summary.duality_gap_max` |
| Table 2 | `multi_spike_n120 unf_closed` | `100.00` | `99.9998730305` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n120.summary.unfolding_gap_closed_pct_mean` |
| Table 2 | `multi_spike_n120 VRAM` | `0.57` | `0.571677494049` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n120.summary.peak_vram_gb_mean` |
| Table 2 | `multi_spike_n120 ker_res` | `7.9e-14` | `7.85135599049e-14` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n120.summary.best_kernel_res_mean` |
| Table 2 | `spiked_snr1_n120 time_mean` | `36.08` | `36.0799440077` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.spiked_snr1_n120.summary.time_s_mean` |
| Table 2 | `spiked_snr1_n120 time_std` | `1.21` | `1.21462729104` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.spiked_snr1_n120.summary.time_s_std` |
| Table 2 | `spiked_snr1_n120 gap_median` | `1.12e-2` | `0.0111735355035` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.spiked_snr1_n120.per_seed.median(duality_gap)` |
| Table 2 | `spiked_snr1_n120 gap_mean` | `1.00e-2` | `0.0100475318181` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.spiked_snr1_n120.summary.duality_gap_mean` |
| Table 2 | `spiked_snr1_n120 gap_max` | `1.62e-2` | `0.0162335371694` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.spiked_snr1_n120.summary.duality_gap_max` |
| Table 2 | `spiked_snr1_n120 unf_closed` | `95.95` | `95.9497615986` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.spiked_snr1_n120.summary.unfolding_gap_closed_pct_mean` |
| Table 2 | `spiked_snr1_n120 VRAM` | `0.57` | `0.574902629852` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.spiked_snr1_n120.summary.peak_vram_gb_mean` |
| Table 2 | `spiked_snr1_n120 ker_res` | `9.8e-12` | `9.76411172963e-12` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.spiked_snr1_n120.summary.best_kernel_res_mean` |
| Table 2 | `multi_spike_n200 time_mean` | `25.65` | `25.64755201` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n200.summary.time_s_mean` |
| Table 2 | `multi_spike_n200 time_std` | `10.46` | `10.4581630457` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n200.summary.time_s_std` |
| Table 2 | `multi_spike_n200 gap_median` | `1.78e-7` | `1.779546538e-07` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n200.per_seed.median(duality_gap)` |
| Table 2 | `multi_spike_n200 gap_mean` | `3.89e-7` | `3.88798708037e-07` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n200.summary.duality_gap_mean` |
| Table 2 | `multi_spike_n200 gap_max` | `1.36e-6` | `1.36035287319e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n200.summary.duality_gap_max` |
| Table 2 | `multi_spike_n200 unf_closed` | `100.00` | `99.9999602846` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n200.summary.unfolding_gap_closed_pct_mean` |
| Table 2 | `multi_spike_n200 VRAM` | `2.97` | `2.96622695923` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n200.summary.peak_vram_gb_mean` |
| Table 2 | `multi_spike_n200 ker_res` | `3.8e-13` | `3.77009492235e-13` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n200.summary.best_kernel_res_mean` |
| Table 2 | `multi_spike_n300 time_mean` | `160.35` | `160.353967566` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n300.summary.time_s_mean` |
| Table 2 | `multi_spike_n300 time_std` | `88.82` | `88.8192854226` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n300.summary.time_s_std` |
| Table 2 | `multi_spike_n300 gap_median` | `1.43e-6` | `1.42550560835e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n300.per_seed.median(duality_gap)` |
| Table 2 | `multi_spike_n300 gap_mean` | `1.23e-3` | `0.00122785060923` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n300.summary.duality_gap_mean` |
| Table 2 | `multi_spike_n300 gap_max` | `6.13e-3` | `0.0061314240643` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n300.summary.duality_gap_max` |
| Table 2 | `multi_spike_n300 unf_closed` | `99.16` | `99.1623423966` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n300.summary.unfolding_gap_closed_pct_mean` |
| Table 2 | `multi_spike_n300 VRAM` | `13.32` | `13.3225772858` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n300.summary.peak_vram_gb_mean` |
| Table 2 | `multi_spike_n300 ker_res` | `1.4e-11` | `1.36393700656e-11` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam1.multi_spike_n300.summary.best_kernel_res_mean` |
| Table 2 | `dense_spiked_sphere_n120 time_mean` | `2.95` | `2.95014788844` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n120.summary.time_s_mean` |
| Table 2 | `dense_spiked_sphere_n120 time_std` | `0.13` | `0.133957232818` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n120.summary.time_s_std` |
| Table 2 | `dense_spiked_sphere_n120 gap_median` | `3.60e-6` | `3.60334831887e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n120.per_seed.median(duality_gap)` |
| Table 2 | `dense_spiked_sphere_n120 gap_mean` | `3.12e-6` | `3.12285748874e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n120.summary.duality_gap_mean` |
| Table 2 | `dense_spiked_sphere_n120 gap_max` | `3.68e-6` | `3.68350921106e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n120.summary.duality_gap_max` |
| Table 2 | `dense_spiked_sphere_n120 unf_closed` | `100.00` | `99.999999981` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n120.summary.unfolding_gap_closed_pct_mean` |
| Table 2 | `dense_spiked_sphere_n120 tighter` | `1.33` | `1.32567427095` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n120.summary.tighter_than_unfolding_x_mean` |
| Table 2 | `dense_spiked_sphere_n120 VRAM` | `0.58` | `0.580884647369` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n120.summary.peak_vram_gb_mean` |
| Table 2 | `dense_spiked_sphere_n120 ker_res` | `1.4e-14` | `1.37281693153e-14` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n120.summary.best_kernel_res_mean` |
| Table 2 | `wide_quadnet_fullrank_n120 time_mean` | `3.61` | `3.60687647481` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n120.summary.time_s_mean` |
| Table 2 | `wide_quadnet_fullrank_n120 time_std` | `0.76` | `0.755489772666` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n120.summary.time_s_std` |
| Table 2 | `wide_quadnet_fullrank_n120 gap_median` | `2.06e-6` | `2.06307388552e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n120.per_seed.median(duality_gap)` |
| Table 2 | `wide_quadnet_fullrank_n120 gap_mean` | `2.19e-6` | `2.19461540125e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n120.summary.duality_gap_mean` |
| Table 2 | `wide_quadnet_fullrank_n120 gap_max` | `3.68e-6` | `3.6797648322e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n120.summary.duality_gap_max` |
| Table 2 | `wide_quadnet_fullrank_n120 unf_closed` | `100.00` | `99.9999999821` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n120.summary.unfolding_gap_closed_pct_mean` |
| Table 2 | `wide_quadnet_fullrank_n120 tighter` | `1.48` | `1.47557660958` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n120.summary.tighter_than_unfolding_x_mean` |
| Table 2 | `wide_quadnet_fullrank_n120 VRAM` | `0.58` | `0.580862522125` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n120.summary.peak_vram_gb_mean` |
| Table 2 | `wide_quadnet_fullrank_n120 ker_res` | `1.1e-14` | `1.08354560056e-14` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n120.summary.best_kernel_res_mean` |
| Table 2 | `dense_spiked_sphere_n200 time_mean` | `11.08` | `11.0814223737` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n200.summary.time_s_mean` |
| Table 2 | `dense_spiked_sphere_n200 time_std` | `2.69` | `2.68872750316` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n200.summary.time_s_std` |
| Table 2 | `dense_spiked_sphere_n200 gap_median` | `8.45e-7` | `8.45141791363e-07` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n200.per_seed.median(duality_gap)` |
| Table 2 | `dense_spiked_sphere_n200 gap_mean` | `8.87e-7` | `8.87064663069e-07` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n200.summary.duality_gap_mean` |
| Table 2 | `dense_spiked_sphere_n200 gap_max` | `1.08e-6` | `1.08292991444e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n200.summary.duality_gap_max` |
| Table 2 | `dense_spiked_sphere_n200 unf_closed` | `100.00` | `99.9999999821` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n200.summary.unfolding_gap_closed_pct_mean` |
| Table 2 | `dense_spiked_sphere_n200 tighter` | `1.32` | `1.31815203489` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n200.summary.tighter_than_unfolding_x_mean` |
| Table 2 | `dense_spiked_sphere_n200 VRAM` | `3.01` | `3.00952548981` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n200.summary.peak_vram_gb_mean` |
| Table 2 | `dense_spiked_sphere_n200 ker_res` | `2.1e-14` | `2.14161969243e-14` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n200.summary.best_kernel_res_mean` |
| Table 2 | `wide_quadnet_fullrank_n200 time_mean` | `37.36` | `37.363869811` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n200.summary.time_s_mean` |
| Table 2 | `wide_quadnet_fullrank_n200 time_std` | `16.39` | `16.3892355846` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n200.summary.time_s_std` |
| Table 2 | `wide_quadnet_fullrank_n200 gap_median` | `2.77e-6` | `2.76645860245e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n200.per_seed.median(duality_gap)` |
| Table 2 | `wide_quadnet_fullrank_n200 gap_mean` | `2.44e-6` | `2.43976653946e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n200.summary.duality_gap_mean` |
| Table 2 | `wide_quadnet_fullrank_n200 gap_max` | `2.80e-6` | `2.80480961139e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n200.summary.duality_gap_max` |
| Table 2 | `wide_quadnet_fullrank_n200 unf_closed` | `97.28` | `97.2817960047` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n200.summary.unfolding_gap_closed_pct_mean` |
| Table 2 | `wide_quadnet_fullrank_n200 tighter` | `1.79` | `1.78863325748` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n200.summary.tighter_than_unfolding_x_mean` |
| Table 2 | `wide_quadnet_fullrank_n200 VRAM` | `3.01` | `3.01173286438` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n200.summary.peak_vram_gb_mean` |
| Table 2 | `wide_quadnet_fullrank_n200 ker_res` | `3.6e-14` | `3.58824818344e-14` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n200.summary.best_kernel_res_mean` |
| Table 2 | `dense_spiked_sphere_n300 time_mean` | `25.61` | `25.6053162159` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n300.summary.time_s_mean` |
| Table 2 | `dense_spiked_sphere_n300 time_std` | `2.67` | `2.6738504385` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n300.summary.time_s_std` |
| Table 2 | `dense_spiked_sphere_n300 gap_median` | `1.52e-6` | `1.51965968565e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n300.per_seed.median(duality_gap)` |
| Table 2 | `dense_spiked_sphere_n300 gap_mean` | `1.52e-6` | `1.51551743178e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n300.summary.duality_gap_mean` |
| Table 2 | `dense_spiked_sphere_n300 gap_max` | `1.54e-6` | `1.54352655625e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n300.summary.duality_gap_max` |
| Table 2 | `dense_spiked_sphere_n300 unf_closed` | `100.00` | `99.9999999882` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n300.summary.unfolding_gap_closed_pct_mean` |
| Table 2 | `dense_spiked_sphere_n300 tighter` | `1.32` | `1.32298489429` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n300.summary.tighter_than_unfolding_x_mean` |
| Table 2 | `dense_spiked_sphere_n300 VRAM` | `13.46` | `13.4604045868` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n300.summary.peak_vram_gb_mean` |
| Table 2 | `dense_spiked_sphere_n300 ker_res` | `2.0e-14` | `1.95223814868e-14` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.dense_spiked_sphere_n300.summary.best_kernel_res_mean` |
| Table 2 | `wide_quadnet_fullrank_n300 time_mean` | `78.53` | `78.5272836072` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n300.summary.time_s_mean` |
| Table 2 | `wide_quadnet_fullrank_n300 time_std` | `32.24` | `32.2359695702` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n300.summary.time_s_std` |
| Table 2 | `wide_quadnet_fullrank_n300 gap_median` | `7.09e-7` | `7.09188701634e-07` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n300.per_seed.median(duality_gap)` |
| Table 2 | `wide_quadnet_fullrank_n300 gap_mean` | `9.45e-7` | `9.45115118241e-07` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n300.summary.duality_gap_mean` |
| Table 2 | `wide_quadnet_fullrank_n300 gap_max` | `1.86e-6` | `1.85576836101e-06` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n300.summary.duality_gap_max` |
| Table 2 | `wide_quadnet_fullrank_n300 unf_closed` | `100.00` | `99.999998985` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n300.summary.unfolding_gap_closed_pct_mean` |
| Table 2 | `wide_quadnet_fullrank_n300 tighter` | `1.67` | `1.67130678946` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n300.summary.tighter_than_unfolding_x_mean` |
| Table 2 | `wide_quadnet_fullrank_n300 VRAM` | `13.47` | `13.4650822639` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n300.summary.peak_vram_gb_mean` |
| Table 2 | `wide_quadnet_fullrank_n300 ker_res` | `5.3e-14` | `5.30204029233e-14` | `tier2_block2_5seed_confirm.json` | `b3a_5seed_confirm.fam2.wide_quadnet_fullrank_n300.summary.best_kernel_res_mean` |
| Table 2 | `NieWang-Trig time_s` | `25.88` | `25.8811608981` | `stage0c_step2_closure.json` | `part3.deterministic_textbook_anchor.nie_wang_trig_n300.time_s` |
| Table 2 | `NieWang-Trig gap` | `2.16e-7` | `2.15731958567e-07` | `stage0c_step2_closure.json` | `part3.deterministic_textbook_anchor.nie_wang_trig_n300.duality_gap` |
| Table 2 | `NieWang-Trig tighter` | `1.99` | `1.99376291403` | `stage0c_step2_closure.json` | `nie_wang_trig_n300.|unfolding_lb|/|cert_lb|` |
| Table 2 | `NieWang-Trig VRAM` | `13.36` | `13.3635106087` | `stage0c_step2_closure.json` | `part3.deterministic_textbook_anchor.nie_wang_trig_n300.peak_vram_gb` |
| Table 2 | `NieWang-Trig ker_res` | `1.9e-15` | `1.93135025727e-15` | `stage0c_step2_closure.json` | `part3.deterministic_textbook_anchor.nie_wang_trig_n300.best_kernel_res` |
| Table 3 | `MNIST n=60 acc` | `95.94` | `95.9433333333` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n60.summary.test_acc_mean*100` |
| Table 3 | `MNIST n=60 time_mean` | `2.86` | `2.85877144057` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n60.summary.time_s_mean` |
| Table 3 | `MNIST n=60 time_std` | `1.27` | `1.26765192239` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n60.summary.time_s_std` |
| Table 3 | `MNIST n=60 L_emp` | `192.598` | `192.59778771` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n60.summary.L_emp_lb_mean` |
| Table 3 | `MNIST n=60 L_cert` | `192.598` | `192.597791191` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n60.summary.L_cert_ub_mean` |
| Table 3 | `MNIST n=60 L_unf` | `241.645` | `241.644587908` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n60.summary.L_unf_ub_mean` |
| Table 3 | `MNIST n=60 tighter` | `1.25` | `1.25277102539` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n60.summary.lipschitz_tighter_than_unfolding_x_mean` |
| Table 3 | `MNIST n=60 gap` | `3.98e-6` | `3.97894780023e-06` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n60.summary.duality_gap_mean` |
| Table 3 | `MNIST n=60 VRAM` | `0.06` | `0.0570678710938` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n60.summary.peak_vram_gb_mean` |
| Table 3 | `MNIST n=120 acc` | `96.01` | `96.01` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n120.summary.test_acc_mean*100` |
| Table 3 | `MNIST n=120 time_mean` | `9.06` | `9.06206142716` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n120.summary.time_s_mean` |
| Table 3 | `MNIST n=120 time_std` | `2.25` | `2.25214753325` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n120.summary.time_s_std` |
| Table 3 | `MNIST n=120 L_emp` | `292.122` | `292.12154181` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n120.summary.L_emp_lb_mean` |
| Table 3 | `MNIST n=120 L_cert` | `292.122` | `292.121546239` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n120.summary.L_cert_ub_mean` |
| Table 3 | `MNIST n=120 L_unf` | `381.525` | `381.524798188` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n120.summary.L_unf_ub_mean` |
| Table 3 | `MNIST n=120 tighter` | `1.31` | `1.30620896822` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n120.summary.lipschitz_tighter_than_unfolding_x_mean` |
| Table 3 | `MNIST n=120 gap` | `3.53e-6` | `3.52777959751e-06` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n120.summary.duality_gap_mean` |
| Table 3 | `MNIST n=120 VRAM` | `0.59` | `0.590342839559` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n120.summary.peak_vram_gb_mean` |
| Table 3 | `MNIST n=200 acc` | `95.73` | `95.7333333333` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n200.summary.test_acc_mean*100` |
| Table 3 | `MNIST n=200 time_mean` | `20.77` | `20.7675045148` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n200.summary.time_s_mean` |
| Table 3 | `MNIST n=200 time_std` | `7.90` | `7.89872875847` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n200.summary.time_s_std` |
| Table 3 | `MNIST n=200 L_emp` | `384.425` | `384.424592623` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n200.summary.L_emp_lb_mean` |
| Table 3 | `MNIST n=200 L_cert` | `384.425` | `384.424597637` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n200.summary.L_cert_ub_mean` |
| Table 3 | `MNIST n=200 L_unf` | `501.228` | `501.228342279` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n200.summary.L_unf_ub_mean` |
| Table 3 | `MNIST n=200 tighter` | `1.30` | `1.29822117085` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n200.summary.lipschitz_tighter_than_unfolding_x_mean` |
| Table 3 | `MNIST n=200 gap` | `2.85e-6` | `2.85301001896e-06` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n200.summary.duality_gap_mean` |
| Table 3 | `MNIST n=200 VRAM` | `3.02` | `3.01966873805` | `tier2_block3_real_ml_and_lanczos.json` | `b4a.by_dim.n200.summary.peak_vram_gb_mean` |
| Table 3 | `MNIST wd0 acc` | `96.55` | `96.55` | `tier2_block4_fairness_patch.json` | `a3_real_mnist_wd0_fullrank_n200.summary.test_acc_mean*100` |
| Table 3 | `MNIST wd0 time_mean` | `57.79` | `57.7864164533` | `tier2_block4_fairness_patch.json` | `a3_real_mnist_wd0_fullrank_n200.summary.time_s_mean` |
| Table 3 | `MNIST wd0 time_std` | `24.37` | `24.3676180693` | `tier2_block4_fairness_patch.json` | `a3_real_mnist_wd0_fullrank_n200.summary.time_s_std` |
| Table 3 | `MNIST wd0 L_emp` | `1165.325` | `1165.32508236` | `tier2_block4_fairness_patch.json` | `a3_real_mnist_wd0_fullrank_n200.summary.L_emp_lb_mean` |
| Table 3 | `MNIST wd0 L_cert` | `1165.325` | `1165.32510286` | `tier2_block4_fairness_patch.json` | `a3_real_mnist_wd0_fullrank_n200.summary.L_cert_ub_mean` |
| Table 3 | `MNIST wd0 L_unf` | `1652.557` | `1652.55743836` | `tier2_block4_fairness_patch.json` | `a3_real_mnist_wd0_fullrank_n200.summary.L_unf_ub_mean` |
| Table 3 | `MNIST wd0 tighter` | `1.42` | `1.41774992515` | `tier2_block4_fairness_patch.json` | `a3_real_mnist_wd0_fullrank_n200.summary.geodesic_lipschitz_tighter_than_unfolding_x_mean` |
| Table 3 | `MNIST wd0 gap` | `4.13e-5` | `4.12637067747e-05` | `tier2_block4_fairness_patch.json` | `a3_real_mnist_wd0_fullrank_n200.summary.duality_gap_mean` |
| Table 3 | `MNIST wd0 VRAM` | `3.04` | `3.03894249598` | `tier2_block4_fairness_patch.json` | `a3_real_mnist_wd0_fullrank_n200.summary.peak_vram_gb_mean` |
| Table B.1 | `sphere n=150 r4 fwd` | `0.98` | `0.984576016665` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=150.r=4.fwd_ms` |
| Table B.1 | `sphere n=150 r4 adj` | `4.68` | `4.68479990959` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=150.r=4.adj_gather_ms` |
| Table B.1 | `sphere n=150 r4 pair` | `5.67` | `5.66937592626` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=150.r=4.pair_ms` |
| Table B.1 | `sphere n=150 r8 pair` | `7.20` | `7.20486390591` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=150.r=8.pair_ms` |
| Table B.1 | `sphere n=200 r4 fwd` | `2.32` | `2.32038402557` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=200.r=4.fwd_ms` |
| Table B.1 | `sphere n=200 r4 adj` | `9.21` | `9.20729589462` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=200.r=4.adj_gather_ms` |
| Table B.1 | `sphere n=200 r4 pair` | `11.53` | `11.5276799202` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=200.r=4.pair_ms` |
| Table B.1 | `sphere n=200 r8 pair` | `17.16` | `17.1632642746` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=200.r=8.pair_ms` |
| Table B.1 | `sphere n=300 r4 fwd` | `9.58` | `9.57798433304` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=300.r=4.fwd_ms` |
| Table B.1 | `sphere n=300 r4 adj` | `33.62` | `33.6174087524` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=300.r=4.adj_gather_ms` |
| Table B.1 | `sphere n=300 r4 pair` | `43.20` | `43.1953930855` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=300.r=4.pair_ms` |
| Table B.1 | `sphere n=300 r8 pair` | `68.99` | `68.9925117493` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.sphere.n=300.r=8.pair_ms` |
| Table B.1 | `bqp n=120 r4 fwd` | `2.10` | `2.09612798691` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=120.r=4.fwd_ms` |
| Table B.1 | `bqp n=120 r4 adj` | `3.19` | `3.1928319931` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=120.r=4.adj_gather_ms` |
| Table B.1 | `bqp n=120 r4 pair` | `5.29` | `5.28895998001` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=120.r=4.pair_ms` |
| Table B.1 | `bqp n=120 r8 pair` | `5.69` | `5.69497609138` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=120.r=8.pair_ms` |
| Table B.1 | `bqp n=200 r4 fwd` | `3.77` | `3.7713919878` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=200.r=4.fwd_ms` |
| Table B.1 | `bqp n=200 r4 adj` | `10.88` | `10.8794879913` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=200.r=4.adj_gather_ms` |
| Table B.1 | `bqp n=200 r4 pair` | `14.65` | `14.6508799791` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=200.r=4.pair_ms` |
| Table B.1 | `bqp n=200 r8 pair` | `19.27` | `19.2675836086` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=200.r=8.pair_ms` |
| Table B.1 | `bqp n=300 r4 fwd` | `14.98` | `14.9800963402` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=300.r=4.fwd_ms` |
| Table B.1 | `bqp n=300 r4 adj` | `40.60` | `40.6000652313` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=300.r=4.adj_gather_ms` |
| Table B.1 | `bqp n=300 r4 pair` | `55.58` | `55.5801615715` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=300.r=4.pair_ms` |
| Table B.1 | `bqp n=300 r8 pair` | `74.56` | `74.5635843277` | `stage0a_trisos_dual_showdown.json` | `part1_updated_roofline.bqp.n=300.r=8.pair_ms` |
| Table C.2 | `n=200 mono_flat_i32_gib` | `1.505` | `1.505` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=200.mono_flat_i32_gib` |
| Table C.2 | `n=200 flat_tri_i32_gib` | `0.753` | `0.753` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=200.flat_tri_i32_gib` |
| Table C.2 | `n=200 a_csr_only_gib` | `2.514` | `2.514` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=200.a_csr_only_gib` |
| Table C.2 | `n=200 shared_mat_buf_gib` | `3.010` | `3.01` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=200.shared_mat_buf_gib` |
| Table C.2 | `n=200 x_tri_buf_gib` | `1.505` | `1.505` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=200.x_tri_buf_gib` |
| Table C.2 | `n=200 solver_5m_vecs_gib` | `2.559` | `2.559` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=200.solver_5m_vecs_gib` |
| Table C.2 | `n=200 steady` | `11.85` | `11.85` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=200.steady_e2e_gib` |
| Table C.2 | `n=200 build` | `10.81` | `10.81` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=200.build_peak_with_p_winv_gib` |
| Table C.2 | `n=250 mono_flat_i32_gib` | `3.667` | `3.667` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=250.mono_flat_i32_gib` |
| Table C.2 | `n=250 flat_tri_i32_gib` | `1.834` | `1.834` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=250.flat_tri_i32_gib` |
| Table C.2 | `n=250 a_csr_only_gib` | `6.122` | `6.122` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=250.a_csr_only_gib` |
| Table C.2 | `n=250 shared_mat_buf_gib` | `7.334` | `7.334` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=250.shared_mat_buf_gib` |
| Table C.2 | `n=250 x_tri_buf_gib` | `3.667` | `3.667` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=250.x_tri_buf_gib` |
| Table C.2 | `n=250 solver_5m_vecs_gib` | `6.210` | `6.21` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=250.solver_5m_vecs_gib` |
| Table C.2 | `n=250 steady` | `28.83` | `28.83` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=250.steady_e2e_gib` |
| Table C.2 | `n=250 build` | `26.32` | `26.32` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=250.build_peak_with_p_winv_gib` |
| Table C.2 | `n=300 mono_flat_i32_gib` | `7.594` | `7.594` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=300.mono_flat_i32_gib` |
| Table C.2 | `n=300 flat_tri_i32_gib` | `3.797` | `3.797` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=300.flat_tri_i32_gib` |
| Table C.2 | `n=300 a_csr_only_gib` | `12.674` | `12.674` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=300.a_csr_only_gib` |
| Table C.2 | `n=300 shared_mat_buf_gib` | `15.188` | `15.188` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=300.shared_mat_buf_gib` |
| Table C.2 | `n=300 x_tri_buf_gib` | `7.594` | `7.594` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=300.x_tri_buf_gib` |
| Table C.2 | `n=300 solver_5m_vecs_gib` | `12.826` | `12.826` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=300.solver_5m_vecs_gib` |
| Table C.2 | `n=300 steady` | `59.67` | `59.67` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=300.steady_e2e_gib` |
| Table C.2 | `n=300 build` | `54.49` | `54.49` | `tier2_block4_fairness_patch.json` | `a1_fair_cusparse_v2.memory_ledger.n=300.build_peak_with_p_winv_gib` |
| Table C.3 | `CDCS n=60 time` | `3.28` | `3.28281990625` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=60.time_s` |
| Table C.3 | `CDCS n=60 ms/it` | `54.7` | `54.7136651042` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=60.ms_per_iter` |
| Table C.3 | `CDCS n=60 res` | `2.13e-1` | `0.213107237618` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=60.primal_res` |
| Table C.3 | `CDCS n=60 VRAM` | `0.93` | `0.929717540741` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=60.peak_vram_gb` |
| Table C.3 | `CDCS n=100 time` | `24.13` | `24.1334819188` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=100.time_s` |
| Table C.3 | `CDCS n=100 ms/it` | `402.2` | `402.224698647` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=100.ms_per_iter` |
| Table C.3 | `CDCS n=100 res` | `3.31e-1` | `0.33105181577` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=100.primal_res` |
| Table C.3 | `CDCS n=100 VRAM` | `3.55` | `3.5460729599` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=100.peak_vram_gb` |
| Table C.3 | `CDCS n=120 time` | `54.04` | `54.0416410863` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=120.time_s` |
| Table C.3 | `CDCS n=120 ms/it` | `900.7` | `900.694018106` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=120.ms_per_iter` |
| Table C.3 | `CDCS n=120 res` | `3.38e-1` | `0.337597603847` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=120.primal_res` |
| Table C.3 | `CDCS n=120 VRAM` | `7.20` | `7.19522953033` | `stage0c_step1_killgates.json` | `gate3.e4_single_eigh_cdcs.n=120.peak_vram_gb` |
| Table C.4 | `fam1_multi_spike_n60 r=16 time` | `0.40` | `0.404345248826` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=16.solve_time_s` |
| Table C.4 | `fam1_multi_spike_n60 r=16 rel_res` | `95.26` | `95.2572782721` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=16.rel_poly_residual*100` |
| Table C.4 | `fam1_multi_spike_n60 r=16 tierA` | `-17.6482` | `-17.6481990595` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=16.cert_tier_a_lb` |
| Table C.4 | `fam1_multi_spike_n60 r=16 tierB` | `-2.5311` | `-2.53105770198` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=16.cert_tier_b_lb` |
| Table C.4 | `fam1_multi_spike_n60 TriSOS LB` | `-1.236141` | `-1.23614126391` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.trisos_dual_lb` |
| Table C.4 | `fam1_multi_spike_n60 TriSOS s` | `5.12` | `5.12048785482` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.trisos_dual_time_s` |
| Table C.4 | `fam1_multi_spike_n60 r=32 time` | `0.65` | `0.64725523442` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=32.solve_time_s` |
| Table C.4 | `fam1_multi_spike_n60 r=32 rel_res` | `90.50` | `90.5032127407` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=32.rel_poly_residual*100` |
| Table C.4 | `fam1_multi_spike_n60 r=32 tierA` | `-17.0627` | `-17.062712392` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=32.cert_tier_a_lb` |
| Table C.4 | `fam1_multi_spike_n60 r=32 tierB` | `-2.4914` | `-2.49136489656` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=32.cert_tier_b_lb` |
| Table C.4 | `fam1_multi_spike_n60 TriSOS LB` | `-1.236141` | `-1.23614126391` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.trisos_dual_lb` |
| Table C.4 | `fam1_multi_spike_n60 TriSOS s` | `5.12` | `5.12048785482` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.trisos_dual_time_s` |
| Table C.4 | `fam1_multi_spike_n60 r=64 time` | `1.05` | `1.05019353982` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=64.solve_time_s` |
| Table C.4 | `fam1_multi_spike_n60 r=64 rel_res` | `81.12` | `81.1240741956` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=64.rel_poly_residual*100` |
| Table C.4 | `fam1_multi_spike_n60 r=64 tierA` | `-16.5671` | `-16.5670607491` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=64.cert_tier_a_lb` |
| Table C.4 | `fam1_multi_spike_n60 r=64 tierB` | `-2.3963` | `-2.39625878422` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.keren_by_rank.r=64.cert_tier_b_lb` |
| Table C.4 | `fam1_multi_spike_n60 TriSOS LB` | `-1.236141` | `-1.23614126391` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.trisos_dual_lb` |
| Table C.4 | `fam1_multi_spike_n60 TriSOS s` | `5.12` | `5.12048785482` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n60.trisos_dual_time_s` |
| Table C.4 | `fam1_multi_spike_n120 r=16 time` | `1.78` | `1.77954335511` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=16.solve_time_s` |
| Table C.4 | `fam1_multi_spike_n120 r=16 rel_res` | `98.77` | `98.7723367572` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=16.rel_poly_residual*100` |
| Table C.4 | `fam1_multi_spike_n120 r=16 tierA` | `-33.3131` | `-33.3131468671` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=16.cert_tier_a_lb` |
| Table C.4 | `fam1_multi_spike_n120 r=16 tierB` | `-2.5250` | `-2.524987664` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=16.cert_tier_b_lb` |
| Table C.4 | `fam1_multi_spike_n120 TriSOS LB` | `-1.202358` | `-1.20235781584` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.trisos_dual_lb` |
| Table C.4 | `fam1_multi_spike_n120 TriSOS s` | `10.78` | `10.7798955375` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.trisos_dual_time_s` |
| Table C.4 | `fam1_multi_spike_n120 r=32 time` | `2.66` | `2.66093790624` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=32.solve_time_s` |
| Table C.4 | `fam1_multi_spike_n120 r=32 rel_res` | `97.52` | `97.5208539503` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=32.rel_poly_residual*100` |
| Table C.4 | `fam1_multi_spike_n120 r=32 tierA` | `-33.0401` | `-33.0401399449` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=32.cert_tier_a_lb` |
| Table C.4 | `fam1_multi_spike_n120 r=32 tierB` | `-2.5147` | `-2.51465580948` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=32.cert_tier_b_lb` |
| Table C.4 | `fam1_multi_spike_n120 TriSOS LB` | `-1.202358` | `-1.20235781584` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.trisos_dual_lb` |
| Table C.4 | `fam1_multi_spike_n120 TriSOS s` | `10.78` | `10.7798955375` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.trisos_dual_time_s` |
| Table C.4 | `fam1_multi_spike_n120 r=64 time` | `4.84` | `4.83980088495` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=64.solve_time_s` |
| Table C.4 | `fam1_multi_spike_n120 r=64 rel_res` | `95.05` | `95.0513219209` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=64.rel_poly_residual*100` |
| Table C.4 | `fam1_multi_spike_n120 r=64 tierA` | `-32.7249` | `-32.724851154` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=64.cert_tier_a_lb` |
| Table C.4 | `fam1_multi_spike_n120 r=64 tierB` | `-2.4991` | `-2.49911076836` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.keren_by_rank.r=64.cert_tier_b_lb` |
| Table C.4 | `fam1_multi_spike_n120 TriSOS LB` | `-1.202358` | `-1.20235781584` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.trisos_dual_lb` |
| Table C.4 | `fam1_multi_spike_n120 TriSOS s` | `10.78` | `10.7798955375` | `stage0c_step2_closure.json` | `part1.fam1_multi_spike_n120.trisos_dual_time_s` |
| Table D.1 | `\texttt{Fam1 MultiSpike} n=12 clarabel` | `-1.20945857` | `-1.20945856755` | `phase0_dual_roofline.json` | `clarabel_opt` |
| Table D.1 | `\texttt{Fam1 MultiSpike} n=12 trisos` | `-1.20945857` | `-1.20945856753` | `phase0_dual_roofline.json` | `trisos_dual_cert_lb` |
| Table D.1 | `\texttt{Fam1 MultiSpike} n=12 abs_err` | `2.02e-11` | `2.02073913158e-11` | `phase0_dual_roofline.json` | `trisos_dual_err_vs_clarabel` |
| Table D.1 | `\texttt{Fam1 MultiSpike} n=15 clarabel` | `-1.02247600` | `-1.02247600345` | `phase0_dual_roofline.json` | `clarabel_opt` |
| Table D.1 | `\texttt{Fam1 MultiSpike} n=15 trisos` | `-1.02247600` | `-1.02247600385` | `phase0_dual_roofline.json` | `trisos_dual_cert_lb` |
| Table D.1 | `\texttt{Fam1 MultiSpike} n=15 abs_err` | `4.04e-10` | `4.0443204341e-10` | `phase0_dual_roofline.json` | `trisos_dual_err_vs_clarabel` |
| Table D.1 | `\texttt{Fam1 Spiked-LowSNR} n=12 clarabel` | `-1.10599793` | `-1.10599792603` | `phase0_v3_fast_check.json` | `clarabel_opt` |
| Table D.1 | `\texttt{Fam1 Spiked-LowSNR} n=12 trisos` | `-1.10600032` | `-1.10600031711` | `phase0_v3_fast_check.json` | `cert_lb` |
| Table D.1 | `\texttt{Fam1 Spiked-LowSNR} n=12 abs_err` | `2.39e-6` | `2.39108188027e-06` | `phase0_v3_fast_check.json` | `abs_err_vs_clarabel` |
| Table D.1 | `\texttt{Fam1 Spiked-LowSNR} n=15 clarabel` | `-1.04659597` | `-1.04659596699` | `phase0_v3_fast_check.json` | `clarabel_opt` |
| Table D.1 | `\texttt{Fam1 Spiked-LowSNR} n=15 trisos` | `-1.04861828` | `-1.04861827736` | `phase0_v3_fast_check.json` | `cert_lb` |
| Table D.1 | `\texttt{Fam1 Spiked-LowSNR} n=15 abs_err` | `2.02e-3` | `0.00202231037306` | `phase0_v3_fast_check.json` | `abs_err_vs_clarabel` |
| Table D.1 | `\texttt{Fam2 Inhom-Sphere} (init.) n=12 clarabel` | `-1.28451937` | `-1.28451936541` | `phase0_v3_fast_check.json` | `clarabel_opt` |
| Table D.1 | `\texttt{Fam2 Inhom-Sphere} (init.) n=12 trisos` | `-1.33981211` | `-1.33981211363` | `phase0_v3_fast_check.json` | `cert_lb` |
| Table D.1 | `\texttt{Fam2 Inhom-Sphere} (init.) n=12 abs_err` | `5.53e-2` | `0.0552927482163` | `phase0_v3_fast_check.json` | `abs_err_vs_clarabel` |
| Table D.1 | `\texttt{Fam2 DenseSpiked} n=12 clarabel` | `-4.02643232` | `-4.02643232007` | `stage0c_step1_killgates.json` | `clarabel_opt` |
| Table D.1 | `\texttt{Fam2 DenseSpiked} n=12 trisos` | `-4.02643234` | `-4.02643234481` | `stage0c_step1_killgates.json` | `cert_lb` |
| Table D.1 | `\texttt{Fam2 DenseSpiked} n=12 abs_err` | `2.47e-8` | `2.47348124205e-08` | `stage0c_step1_killgates.json` | `abs_err_vs_clarabel` |
| Table D.1 | `\texttt{Fam2 WideQuadNet} n=12 clarabel` | `-2.46339588` | `-2.4633958789` | `stage0c_step1_killgates.json` | `clarabel_opt` |
| Table D.1 | `\texttt{Fam2 WideQuadNet} n=12 trisos` | `-2.46339590` | `-2.46339589566` | `stage0c_step1_killgates.json` | `cert_lb` |
| Table D.1 | `\texttt{Fam2 WideQuadNet} n=12 abs_err` | `1.68e-8` | `1.67581131194e-08` | `stage0c_step1_killgates.json` | `abs_err_vs_clarabel` |
| Table D.1 | `\texttt{Real-MNIST PolyMLP} n=12 clarabel` | `-2540.33147191` | `-2540.33147191` | `tier2_block3_real_ml_and_lanczos.json` | `clarabel_opt` |
| Table D.1 | `\texttt{Real-MNIST PolyMLP} n=12 trisos` | `-2540.33150492` | `-2540.33150492` | `tier2_block3_real_ml_and_lanczos.json` | `cert_lb` |
| Table D.1 | `\texttt{Real-MNIST PolyMLP} n=12 abs_err` | `3.30e-5` | `3.30093062075e-05` | `tier2_block3_real_ml_and_lanczos.json` | `abs_err_vs_clarabel` |
| Table D.2 | `GD 8 best_ub` | `-1.085572` | `-1.08557238984` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=8.gd_best_ub` |
| Table D.2 | `GD 8 p25_ub` | `-0.256132` | `-0.256132441901` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=8.gd_p25_ub` |
| Table D.2 | `GD 8 med_ub` | `-0.256132` | `-0.256132441901` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=8.gd_median_ub` |
| Table D.2 | `GD 8 time_s` | `2.85` | `2.8458785871` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=8.time_s` |
| Table D.2 | `GD 32 best_ub` | `-1.234267` | `-1.23426656446` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=32.gd_best_ub` |
| Table D.2 | `GD 32 p25_ub` | `-0.256132` | `-0.256132441901` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=32.gd_p25_ub` |
| Table D.2 | `GD 32 med_ub` | `-0.256132` | `-0.256132441901` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=32.gd_median_ub` |
| Table D.2 | `GD 32 time_s` | `8.74` | `8.7385910321` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=32.time_s` |
| Table D.2 | `GD 48 best_ub` | `-1.085572` | `-1.08557238984` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=48.gd_best_ub` |
| Table D.2 | `GD 48 p25_ub` | `-0.256132` | `-0.256132441901` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=48.gd_p25_ub` |
| Table D.2 | `GD 48 med_ub` | `-0.256132` | `-0.256132441901` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=48.gd_median_ub` |
| Table D.2 | `GD 48 time_s` | `12.97` | `12.9707183372` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=48.time_s` |
| Table D.2 | `GD 128 best_ub` | `-1.085572` | `-1.08557238984` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=128.gd_best_ub` |
| Table D.2 | `GD 128 p25_ub` | `-0.256132` | `-0.256132441901` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=128.gd_p25_ub` |
| Table D.2 | `GD 128 med_ub` | `-0.256132` | `-0.256132441901` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=128.gd_median_ub` |
| Table D.2 | `GD 128 time_s` | `34.87` | `34.8728746064` | `tier2_block4_fairness_patch.json` | `a2.symmetric_adaptive_gd.starts=128.time_s` |
| Table D.2 | `TriSOS UB` | `-1.234267` | `-1.23426656446` | `tier2_block4_fairness_patch.json` | `a2.moment_rounded_refined_ub` |
| Table D.2 | `TriSOS time` | `36.60` | `36.6029213248` | `tier2_block4_fairness_patch.json` | `a2.trisos_time_s` |
| Table D.2 | `TriSOS LB` | `-1.234267` | `-1.23426657738` | `tier2_block4_fairness_patch.json` | `a2.trisos_cert_lb` |
| Table D.2 | `TriSOS round gap` | `1.29e-8` | `1.29219988043e-08` | `tier2_block4_fairness_patch.json` | `a2.moment_round_cert_gap` |
| Table E.1 | `fam1_multi_spike_n120 TriSOS s` | `12.09` | `12.0936496587` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.trisos_time_s_mean` |
| Table E.1 | `fam1_multi_spike_n120 TriSOS gap` | `6.6e-7` | `6.61306671702e-07` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.trisos_gap_mean` |
| Table E.1 | `fam1_multi_spike_n120 NoZperp s` | `22.25` | `22.2511899518` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.fair_nozperp_time_s_mean` |
| Table E.1 | `fam1_multi_spike_n120 NoZperp gap` | `1.6e-4` | `0.000160124160201` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.fair_nozperp_gap_mean` |
| Table E.1 | `fam1_multi_spike_n120 NoZperp ratio` | `1.85` | `1.85044201444` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.speedup_vs_fair_nozperp_x_mean` |
| Table E.1 | `fam1_multi_spike_n120 NoEsc s` | `12.86` | `12.8616562321` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.no_escape_time_s_mean` |
| Table E.1 | `fam1_multi_spike_n120 NoEsc gap` | `3.4e-7` | `3.40137249019e-07` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.no_escape_gap_mean` |
| Table E.1 | `fam1_multi_spike_n120 NoEsc ratio` | `1.07` | `1.06560784406` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.speedup_vs_no_escape_x_mean` |
| Table E.1 | `fam1_multi_spike_n120 SpecBM s` | `33.41` | `33.4138413429` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.fixed_specbm_time_s_mean` |
| Table E.1 | `fam1_multi_spike_n120 SpecBM gap` | `2.5e-3` | `0.00249423333673` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.fixed_specbm_gap_mean` |
| Table E.1 | `fam1_multi_spike_n120 SpecBM ratio` | `2.77` | `2.76755425875` | `stage0c_step2_closure.json` | `part4.fam1_multi_spike_n120.summary.speedup_vs_fixed_specbm_x_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 TriSOS s` | `2.81` | `2.80705385997` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.trisos_time_s_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 TriSOS gap` | `2.8e-6` | `2.80591287562e-06` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.trisos_gap_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 NoZperp s` | `16.14` | `16.1373474474` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.fair_nozperp_time_s_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 NoZperp gap` | `3.9e-4` | `0.000389807310309` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.fair_nozperp_gap_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 NoZperp ratio` | `5.76` | `5.7562173403` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.speedup_vs_fair_nozperp_x_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 NoEsc s` | `2.71` | `2.7102145326` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.no_escape_time_s_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 NoEsc gap` | `2.8e-6` | `2.8059115176e-06` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.no_escape_gap_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 NoEsc ratio` | `0.97` | `0.966550204063` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.speedup_vs_no_escape_x_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 SpecBM s` | `8.71` | `8.71020592594` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.fixed_specbm_time_s_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 SpecBM gap` | `3.4e-7` | `3.36595321305e-07` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.fixed_specbm_gap_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 SpecBM ratio` | `3.09` | `3.09467056925` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.speedup_vs_fixed_specbm_x_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 UnwSph s` | `6.76` | `6.75947848087` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.unwsph_time_s_mean` |
| Table E.1 | `fam2_dense_spiked_sphere_n120 UnwSph ratio` | `2.41` | `2.40918084388` | `stage0c_step2_closure.json` | `part4.fam2_dense_spiked_sphere_n120.summary.speedup_vs_unwsph_x_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 TriSOS s` | `3.34` | `3.34429852727` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.trisos_time_s_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 TriSOS gap` | `2.8e-6` | `2.77477214993e-06` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.trisos_gap_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 NoZperp s` | `18.43` | `18.4332465073` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.fair_nozperp_time_s_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 NoZperp gap` | `1.1e-3` | `0.00113356306933` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.fair_nozperp_gap_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 NoZperp ratio` | `5.51` | `5.51228932741` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.speedup_vs_fair_nozperp_x_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 NoEsc s` | `2.96` | `2.95994136793` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.no_escape_time_s_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 NoEsc gap` | `2.8e-6` | `2.77477063437e-06` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.no_escape_gap_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 NoEsc ratio` | `0.89` | `0.886291932` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.speedup_vs_no_escape_x_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 SpecBM s` | `8.33` | `8.328925378` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.fixed_specbm_time_s_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 SpecBM gap` | `8.0e-7` | `8.01205785013e-07` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.fixed_specbm_gap_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 SpecBM ratio` | `2.50` | `2.50398183325` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.speedup_vs_fixed_specbm_x_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 UnwSph s` | `7.99` | `7.98667869841` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.unwsph_time_s_mean` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n120 UnwSph ratio` | `2.41` | `2.40939266952` | `stage0c_step2_closure.json` | `part4.fam2_wide_quadnet_fullrank_n120.summary.speedup_vs_unwsph_x_mean` |
| Table E.1 | `fam1_multi_spike_n200 TriSOS s` | `30.83` | `30.8271027841` | `stage0c_step1_killgates.json` | `gate2.fam1_multi_spike_n200.trisos_dual.time_s` |
| Table E.1 | `fam1_multi_spike_n200 TriSOS gap` | `1.1e-8` | `1.1406484421e-08` | `stage0c_step1_killgates.json` | `gate2.fam1_multi_spike_n200.trisos_dual.duality_gap` |
| Table E.1 | `fam1_multi_spike_n200 NoZperp s` | `49.91` | `49.9119281499` | `stage0c_step1_killgates.json` | `gate2.fam1_multi_spike_n200.nozperp_equalized.time_s` |
| Table E.1 | `fam1_multi_spike_n200 NoZperp gap` | `9.9e-5` | `9.87937113502e-05` | `stage0c_step1_killgates.json` | `gate2.fam1_multi_spike_n200.nozperp_equalized.duality_gap` |
| Table E.1 | `fam1_multi_spike_n200 NoZperp ratio` | `1.62` | `1.61909241032` | `stage0c_step1_killgates.json` | `gate2.fam1_multi_spike_n200.speedup_vs_nozperp_x` |
| Table E.1 | `fam1_multi_spike_n200 SpecBM s` | `44.71` | `44.7131286878` | `stage0c_step1_killgates.json` | `gate2.fam1_multi_spike_n200.specbm_fixed_exact.time_s` |
| Table E.1 | `fam1_multi_spike_n200 SpecBM gap` | `9.4e-3` | `0.00942749176953` | `stage0c_step1_killgates.json` | `gate2.fam1_multi_spike_n200.specbm_fixed_exact.duality_gap` |
| Table E.1 | `fam1_multi_spike_n200 SpecBM ratio` | `1.45` | `1.45044861987` | `stage0c_step1_killgates.json` | `gate2.fam1_multi_spike_n200.speedup_vs_specbm_x` |
| Table E.1 | `fam2_dense_spiked_sphere_n200 TriSOS s` | `7.04` | `7.04194708727` | `stage0c_step1_killgates.json` | `gate2.fam2_dense_spiked_sphere_n200.trisos_dual.time_s` |
| Table E.1 | `fam2_dense_spiked_sphere_n200 TriSOS gap` | `8.6e-7` | `8.61405672048e-07` | `stage0c_step1_killgates.json` | `gate2.fam2_dense_spiked_sphere_n200.trisos_dual.duality_gap` |
| Table E.1 | `fam2_dense_spiked_sphere_n200 NoZperp s` | `55.39` | `55.3895266568` | `stage0c_step1_killgates.json` | `gate2.fam2_dense_spiked_sphere_n200.nozperp_equalized.time_s` |
| Table E.1 | `fam2_dense_spiked_sphere_n200 NoZperp gap` | `3.7e-4` | `0.000373648311622` | `stage0c_step1_killgates.json` | `gate2.fam2_dense_spiked_sphere_n200.nozperp_equalized.duality_gap` |
| Table E.1 | `fam2_dense_spiked_sphere_n200 NoZperp ratio` | `7.87` | `7.86565504829` | `stage0c_step1_killgates.json` | `gate2.fam2_dense_spiked_sphere_n200.speedup_vs_nozperp_x` |
| Table E.1 | `fam2_dense_spiked_sphere_n200 SpecBM s` | `38.69` | `38.690561058` | `stage0c_step1_killgates.json` | `gate2.fam2_dense_spiked_sphere_n200.specbm_fixed_exact.time_s` |
| Table E.1 | `fam2_dense_spiked_sphere_n200 SpecBM gap` | `1.6e-6` | `1.63064406921e-06` | `stage0c_step1_killgates.json` | `gate2.fam2_dense_spiked_sphere_n200.specbm_fixed_exact.duality_gap` |
| Table E.1 | `fam2_dense_spiked_sphere_n200 SpecBM ratio` | `5.49` | `5.49429874699` | `stage0c_step1_killgates.json` | `gate2.fam2_dense_spiked_sphere_n200.speedup_vs_specbm_x` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n200 TriSOS s` | `21.73` | `21.7302444316` | `stage0c_step1_killgates.json` | `gate2.fam2_wide_quadnet_fullrank_n200.trisos_dual.time_s` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n200 TriSOS gap` | `2.8e-6` | `2.79956279122e-06` | `stage0c_step1_killgates.json` | `gate2.fam2_wide_quadnet_fullrank_n200.trisos_dual.duality_gap` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n200 NoZperp s` | `58.99` | `58.9907747107` | `stage0c_step1_killgates.json` | `gate2.fam2_wide_quadnet_fullrank_n200.nozperp_equalized.time_s` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n200 NoZperp gap` | `8.1e-4` | `0.00081334592329` | `stage0c_step1_killgates.json` | `gate2.fam2_wide_quadnet_fullrank_n200.nozperp_equalized.duality_gap` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n200 NoZperp ratio` | `2.71` | `2.71468528098` | `stage0c_step1_killgates.json` | `gate2.fam2_wide_quadnet_fullrank_n200.speedup_vs_nozperp_x` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n200 SpecBM s` | `40.10` | `40.0963564515` | `stage0c_step1_killgates.json` | `gate2.fam2_wide_quadnet_fullrank_n200.specbm_fixed_exact.time_s` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n200 SpecBM gap` | `6.3e-5` | `6.29785276474e-05` | `stage0c_step1_killgates.json` | `gate2.fam2_wide_quadnet_fullrank_n200.specbm_fixed_exact.duality_gap` |
| Table E.1 | `fam2_wide_quadnet_fullrank_n200 SpecBM ratio` | `1.85` | `1.84518662814` | `stage0c_step1_killgates.json` | `gate2.fam2_wide_quadnet_fullrank_n200.speedup_vs_specbm_x` |
| Table E.2 | `fam1_multi_spike_n120 r1_s30 s` | `0.37` | `0.367830838077` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n120.grid.r1_s30.time_cert_s` |
| Table E.2 | `fam1_multi_spike_n120 r1_s30 diff` | `1.0e-8` | `1.0256417049e-08` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n120.grid.r1_s30.abs_diff_vs_r4_s80` |
| Table E.2 | `fam1_multi_spike_n120 r1_s50 s` | `0.43` | `0.431708205491` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n120.grid.r1_s50.time_cert_s` |
| Table E.2 | `fam1_multi_spike_n120 r1_s50 diff` | `8.2e-12` | `8.22986123694e-12` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n120.grid.r1_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `fam1_multi_spike_n120 r2_s50 s` | `0.83` | `0.829843697138` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n120.grid.r2_s50.time_cert_s` |
| Table E.2 | `fam1_multi_spike_n120 r2_s50 ovh%` | `6.9` | `6.92170475522` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n120.grid.r2_s50.cert_overhead_pct_of_solve` |
| Table E.2 | `fam1_multi_spike_n120 r2_s50 diff` | `8.2e-12` | `8.22986123694e-12` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n120.grid.r2_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `fam1_multi_spike_n120 r4_s80 s` | `1.78` | `1.77548523713` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n120.grid.r4_s80.time_cert_s` |
| Table E.2 | `fam1_multi_spike_n120 r2_s50 rel` | `6.8e-12` | `6.84476842199e-12` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n120.grid.r2_s50.abs_diff/|ref|` |
| Table E.2 | `fam1_multi_spike_n200 r1_s30 s` | `0.69` | `0.68968745973` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n200.grid.r1_s30.time_cert_s` |
| Table E.2 | `fam1_multi_spike_n200 r1_s30 diff` | `2.7e-8` | `2.73983644661e-08` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n200.grid.r1_s30.abs_diff_vs_r4_s80` |
| Table E.2 | `fam1_multi_spike_n200 r1_s50 s` | `0.90` | `0.899957552552` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n200.grid.r1_s50.time_cert_s` |
| Table E.2 | `fam1_multi_spike_n200 r1_s50 diff` | `4.5e-11` | `4.51794157641e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n200.grid.r1_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `fam1_multi_spike_n200 r2_s50 s` | `1.62` | `1.6187834153` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n200.grid.r2_s50.time_cert_s` |
| Table E.2 | `fam1_multi_spike_n200 r2_s50 ovh%` | `5.4` | `5.44646929127` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n200.grid.r2_s50.cert_overhead_pct_of_solve` |
| Table E.2 | `fam1_multi_spike_n200 r2_s50 diff` | `1.2e-11` | `1.22519772106e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n200.grid.r2_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `fam1_multi_spike_n200 r4_s80 s` | `3.00` | `3.00028298236` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n200.grid.r4_s80.time_cert_s` |
| Table E.2 | `fam1_multi_spike_n200 r2_s50 rel` | `1.0e-11` | `1.00502425198e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam1_multi_spike_n200.grid.r2_s50.abs_diff/|ref|` |
| Table E.2 | `fam2_wide_quadnet_n120 r1_s30 s` | `0.05` | `0.0504619870335` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n120.grid.r1_s30.time_cert_s` |
| Table E.2 | `fam2_wide_quadnet_n120 r1_s30 diff` | `2.4e-11` | `2.39790409751e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n120.grid.r1_s30.abs_diff_vs_r4_s80` |
| Table E.2 | `fam2_wide_quadnet_n120 r1_s50 s` | `0.09` | `0.0902748014778` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n120.grid.r1_s50.time_cert_s` |
| Table E.2 | `fam2_wide_quadnet_n120 r1_s50 diff` | `2.4e-11` | `2.39568365146e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n120.grid.r1_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `fam2_wide_quadnet_n120 r2_s50 s` | `0.14` | `0.13899891451` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n120.grid.r2_s50.time_cert_s` |
| Table E.2 | `fam2_wide_quadnet_n120 r2_s50 ovh%` | `4.2` | `4.23817366516` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n120.grid.r2_s50.cert_overhead_pct_of_solve` |
| Table E.2 | `fam2_wide_quadnet_n120 r2_s50 diff` | `1.3e-11` | `1.28883570483e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n120.grid.r2_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `fam2_wide_quadnet_n120 r4_s80 s` | `0.33` | `0.332137132064` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n120.grid.r4_s80.time_cert_s` |
| Table E.2 | `fam2_wide_quadnet_n120 r2_s50 rel` | `4.0e-12` | `3.96311805261e-12` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n120.grid.r2_s50.abs_diff/|ref|` |
| Table E.2 | `fam2_wide_quadnet_n200 r1_s30 s` | `0.28` | `0.277184035629` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n200.grid.r1_s30.time_cert_s` |
| Table E.2 | `fam2_wide_quadnet_n200 r1_s30 diff` | `5.2e-11` | `5.16342524293e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n200.grid.r1_s30.abs_diff_vs_r4_s80` |
| Table E.2 | `fam2_wide_quadnet_n200 r1_s50 s` | `0.29` | `0.287863682024` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n200.grid.r1_s50.time_cert_s` |
| Table E.2 | `fam2_wide_quadnet_n200 r1_s50 diff` | `5.2e-11` | `5.1631587894e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n200.grid.r1_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `fam2_wide_quadnet_n200 r2_s50 s` | `0.42` | `0.420573610812` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n200.grid.r2_s50.time_cert_s` |
| Table E.2 | `fam2_wide_quadnet_n200 r2_s50 ovh%` | `1.7` | `1.66688591721` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n200.grid.r2_s50.cert_overhead_pct_of_solve` |
| Table E.2 | `fam2_wide_quadnet_n200 r2_s50 diff` | `5.2e-11` | `5.16271470019e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n200.grid.r2_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `fam2_wide_quadnet_n200 r4_s80 s` | `0.86` | `0.864739377983` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n200.grid.r4_s80.time_cert_s` |
| Table E.2 | `fam2_wide_quadnet_n200 r2_s50 rel` | `2.2e-11` | `2.24409711979e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.fam2_wide_quadnet_n200.grid.r2_s50.abs_diff/|ref|` |
| Table E.2 | `real_mnist_polymlp_n120 r1_s30 s` | `0.09` | `0.0867325114086` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n120.grid.r1_s30.time_cert_s` |
| Table E.2 | `real_mnist_polymlp_n120 r1_s30 diff` | `9.3e-10` | `9.31322574615e-10` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n120.grid.r1_s30.abs_diff_vs_r4_s80` |
| Table E.2 | `real_mnist_polymlp_n120 r1_s50 s` | `0.09` | `0.0871384227648` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n120.grid.r1_s50.time_cert_s` |
| Table E.2 | `real_mnist_polymlp_n120 r1_s50 diff` | `4.9e-10` | `4.94765117764e-10` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n120.grid.r1_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `real_mnist_polymlp_n120 r2_s50 s` | `0.17` | `0.167317510583` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n120.grid.r2_s50.time_cert_s` |
| Table E.2 | `real_mnist_polymlp_n120 r2_s50 ovh%` | `2.3` | `2.29399341282` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n120.grid.r2_s50.cert_overhead_pct_of_solve` |
| Table E.2 | `real_mnist_polymlp_n120 r2_s50 diff` | `1.1e-9` | `1.13504938781e-09` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n120.grid.r2_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `real_mnist_polymlp_n120 r4_s80 s` | `0.31` | `0.30926130712` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n120.grid.r4_s80.time_cert_s` |
| Table E.2 | `real_mnist_polymlp_n120 r2_s50 rel` | `1.3e-14` | `1.32232102791e-14` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n120.grid.r2_s50.abs_diff/|ref|` |
| Table E.2 | `real_mnist_polymlp_n200 r1_s30 s` | `0.27` | `0.266035495326` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n200.grid.r1_s30.time_cert_s` |
| Table E.2 | `real_mnist_polymlp_n200 r1_s30 diff` | `1.0e-5` | `1.04474602267e-05` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n200.grid.r1_s30.abs_diff_vs_r4_s80` |
| Table E.2 | `real_mnist_polymlp_n200 r1_s50 s` | `0.23` | `0.229893092997` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n200.grid.r1_s50.time_cert_s` |
| Table E.2 | `real_mnist_polymlp_n200 r1_s50 diff` | `1.0e-5` | `1.04503124021e-05` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n200.grid.r1_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `real_mnist_polymlp_n200 r2_s50 s` | `0.40` | `0.401278318837` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n200.grid.r2_s50.time_cert_s` |
| Table E.2 | `real_mnist_polymlp_n200 r2_s50 ovh%` | `1.6` | `1.61227201418` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n200.grid.r2_s50.cert_overhead_pct_of_solve` |
| Table E.2 | `real_mnist_polymlp_n200 r2_s50 diff` | `4.9e-6` | `4.88158548251e-06` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n200.grid.r2_s50.abs_diff_vs_r4_s80` |
| Table E.2 | `real_mnist_polymlp_n200 r4_s80 s` | `0.82` | `0.822154035792` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n200.grid.r4_s80.time_cert_s` |
| Table E.2 | `real_mnist_polymlp_n200 r2_s50 rel` | `3.4e-11` | `3.36340118085e-11` | `tier2_block3_real_ml_and_lanczos.json` | `b4b.real_mnist_polymlp_n200.grid.r2_s50.abs_diff/|ref|` |
| Table F.1 | `blown_c5_n15_scaled=True gw_lb` | `-1.8350` | `-1.83498818579` | `fig5_bqp_honest_failure_boundary.csv` | `blown_c5_n15_scaled=True.gw_lb` |
| Table F.1 | `blown_c5_n15_scaled=True cert_lb` | `-1.4810` | `-1.48103824014` | `fig5_bqp_honest_failure_boundary.csv` | `blown_c5_n15_scaled=True.cert_lb` |
| Table F.1 | `blown_c5_n15_scaled=True primal_ub` | `-1.4517` | `-1.45165646818` | `fig5_bqp_honest_failure_boundary.csv` | `blown_c5_n15_scaled=True.primal_ub` |
| Table F.1 | `blown_c5_n15_scaled=True gap` | `2.03e-2` | `0.020270858191` | `fig5_bqp_honest_failure_boundary.csv` | `blown_c5_n15_scaled=True.duality_gap` |
| Table F.1 | `blown_c5_n15_scaled=True gw_closed` | `+92.3` | `92.3351576157` | `fig5_bqp_honest_failure_boundary.csv` | `blown_c5_n15_scaled=True.gw_gap_closed_pct` |
| Table F.1 | `blown_c5_n15_scaled=False gw_lb` | `-1.8350` | `-1.83498818579` | `fig5_bqp_honest_failure_boundary.csv` | `blown_c5_n15_scaled=False.gw_lb` |
| Table F.1 | `blown_c5_n15_scaled=False cert_lb` | `-1.4797` | `-1.47969433799` | `fig5_bqp_honest_failure_boundary.csv` | `blown_c5_n15_scaled=False.cert_lb` |
| Table F.1 | `blown_c5_n15_scaled=False primal_ub` | `-1.4517` | `-1.45165646818` | `fig5_bqp_honest_failure_boundary.csv` | `blown_c5_n15_scaled=False.primal_ub` |
| Table F.1 | `blown_c5_n15_scaled=False gap` | `1.93e-2` | `0.01931153685` | `fig5_bqp_honest_failure_boundary.csv` | `blown_c5_n15_scaled=False.duality_gap` |
| Table F.1 | `blown_c5_n15_scaled=False gw_closed` | `+92.7` | `92.6857422642` | `fig5_bqp_honest_failure_boundary.csv` | `blown_c5_n15_scaled=False.gw_gap_closed_pct` |
| Table F.1 | `blown_c5_qplib_bqp_n60 gw_lb (3-seed mean)` | `-1.8813` | `-1.88131969612` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n60.mean(per_seed.gw_lasserre1_lb)` |
| Table F.1 | `blown_c5_qplib_bqp_n60 cert_lb (3-seed mean)` | `-1.7283` | `-1.72828130441` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n60.mean(per_seed.cert_lb)` |
| Table F.1 | `blown_c5_qplib_bqp_n60 primal_ub (3-seed mean)` | `-1.4720` | `-1.47200281856` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n60.mean(per_seed.primal_ub)` |
| Table F.1 | `blown_c5_qplib_bqp_n60 gap (3-seed mean)` | `1.68e-1` | `0.168363167606` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n60.summary.duality_gap_mean` |
| Table F.1 | `blown_c5_qplib_bqp_n60 gw_closed (3-seed mean)` | `+37.4` | `37.402259105` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n60.summary.gw_gap_closed_pct_mean` |
| Table F.1 | `blown_c5_qplib_bqp_n120 gw_lb (3-seed mean)` | `-1.8907` | `-1.89073629141` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n120.mean(per_seed.gw_lasserre1_lb)` |
| Table F.1 | `blown_c5_qplib_bqp_n120 cert_lb (3-seed mean)` | `-1.7308` | `-1.73076689466` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n120.mean(per_seed.cert_lb)` |
| Table F.1 | `blown_c5_qplib_bqp_n120 primal_ub (3-seed mean)` | `-1.4808` | `-1.48077900343` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n120.mean(per_seed.primal_ub)` |
| Table F.1 | `blown_c5_qplib_bqp_n120 gap (3-seed mean)` | `1.40e-1` | `0.140483098045` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n120.summary.duality_gap_mean` |
| Table F.1 | `blown_c5_qplib_bqp_n120 gw_closed (3-seed mean)` | `+39.0` | `38.9906639047` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n120.summary.gw_gap_closed_pct_mean` |
| Table F.1 | `blown_c5_qplib_bqp_n200 gw_lb (3-seed mean)` | `-1.8983` | `-1.89828469816` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n200.mean(per_seed.gw_lasserre1_lb)` |
| Table F.1 | `blown_c5_qplib_bqp_n200 cert_lb (3-seed mean)` | `-1.7712` | `-1.77124140633` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n200.mean(per_seed.cert_lb)` |
| Table F.1 | `blown_c5_qplib_bqp_n200 primal_ub (3-seed mean)` | `-1.4857` | `-1.48565837337` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n200.mean(per_seed.primal_ub)` |
| Table F.1 | `blown_c5_qplib_bqp_n200 gap (3-seed mean)` | `7.95e-2` | `0.0795061906778` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n200.summary.duality_gap_mean` |
| Table F.1 | `blown_c5_qplib_bqp_n200 gw_closed (3-seed mean)` | `+30.8` | `30.7886884881` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n200.summary.gw_gap_closed_pct_mean` |
| Table F.1 | `blown_c5_qplib_bqp_n250 gw_lb (3-seed mean)` | `-1.8909` | `-1.89093911938` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n250.mean(per_seed.gw_lasserre1_lb)` |
| Table F.1 | `blown_c5_qplib_bqp_n250 cert_lb (3-seed mean)` | `-1.7900` | `-1.79003272836` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n250.mean(per_seed.cert_lb)` |
| Table F.1 | `blown_c5_qplib_bqp_n250 primal_ub (3-seed mean)` | `-1.4771` | `-1.47712537561` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n250.mean(per_seed.primal_ub)` |
| Table F.1 | `blown_c5_qplib_bqp_n250 gap (3-seed mean)` | `7.10e-2` | `0.0709989271299` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n250.summary.duality_gap_mean` |
| Table F.1 | `blown_c5_qplib_bqp_n250 gw_closed (3-seed mean)` | `+24.4` | `24.3779256097` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_c5_qplib_bqp_n250.summary.gw_gap_closed_pct_mean` |
| Table F.1 | `blown_petersen_qplib_bqp_n60 gw_lb (3-seed mean)` | `-1.7053` | `-1.70525722438` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n60.mean(per_seed.gw_lasserre1_lb)` |
| Table F.1 | `blown_petersen_qplib_bqp_n60 cert_lb (3-seed mean)` | `-1.7380` | `-1.73803316138` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n60.mean(per_seed.cert_lb)` |
| Table F.1 | `blown_petersen_qplib_bqp_n60 primal_ub (3-seed mean)` | `-1.5668` | `-1.56682561134` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n60.mean(per_seed.primal_ub)` |
| Table F.1 | `blown_petersen_qplib_bqp_n60 gap (3-seed mean)` | `1.05e-1` | `0.105369139016` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n60.summary.duality_gap_mean` |
| Table F.1 | `blown_petersen_qplib_bqp_n60 gw_closed (3-seed mean)` | `-23.6` | `-23.5721259945` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n60.summary.gw_gap_closed_pct_mean` |
| Table F.1 | `blown_petersen_qplib_bqp_n120 gw_lb (3-seed mean)` | `-1.7218` | `-1.7217713603` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n120.mean(per_seed.gw_lasserre1_lb)` |
| Table F.1 | `blown_petersen_qplib_bqp_n120 cert_lb (3-seed mean)` | `-1.7186` | `-1.71860004068` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n120.mean(per_seed.cert_lb)` |
| Table F.1 | `blown_petersen_qplib_bqp_n120 primal_ub (3-seed mean)` | `-1.5862` | `-1.58621085125` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n120.mean(per_seed.primal_ub)` |
| Table F.1 | `blown_petersen_qplib_bqp_n120 gap (3-seed mean)` | `5.61e-2` | `0.0561417148032` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n120.summary.duality_gap_mean` |
| Table F.1 | `blown_petersen_qplib_bqp_n120 gw_closed (3-seed mean)` | `+2.5` | `2.54070191794` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n120.summary.gw_gap_closed_pct_mean` |
| Table F.1 | `blown_petersen_qplib_bqp_n200 gw_lb (3-seed mean)` | `-1.7225` | `-1.72245059599` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n200.mean(per_seed.gw_lasserre1_lb)` |
| Table F.1 | `blown_petersen_qplib_bqp_n200 cert_lb (3-seed mean)` | `-1.7236` | `-1.72360492026` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n200.mean(per_seed.cert_lb)` |
| Table F.1 | `blown_petersen_qplib_bqp_n200 primal_ub (3-seed mean)` | `-1.5874` | `-1.58740318692` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n200.mean(per_seed.primal_ub)` |
| Table F.1 | `blown_petersen_qplib_bqp_n200 gap (3-seed mean)` | `2.19e-2` | `0.0219323726227` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n200.summary.duality_gap_mean` |
| Table F.1 | `blown_petersen_qplib_bqp_n200 gw_closed (3-seed mean)` | `-0.8` | `-0.761605766595` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n200.summary.gw_gap_closed_pct_mean` |
| Table F.1 | `blown_petersen_qplib_bqp_n250 gw_lb (3-seed mean)` | `-1.7276` | `-1.72760344465` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n250.mean(per_seed.gw_lasserre1_lb)` |
| Table F.1 | `blown_petersen_qplib_bqp_n250 cert_lb (3-seed mean)` | `-1.7338` | `-1.73377236486` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n250.mean(per_seed.cert_lb)` |
| Table F.1 | `blown_petersen_qplib_bqp_n250 primal_ub (3-seed mean)` | `-1.5911` | `-1.59112907625` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n250.mean(per_seed.primal_ub)` |
| Table F.1 | `blown_petersen_qplib_bqp_n250 gap (3-seed mean)` | `2.32e-2` | `0.0231814173079` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n250.summary.duality_gap_mean` |
| Table F.1 | `blown_petersen_qplib_bqp_n250 gw_closed (3-seed mean)` | `-4.5` | `-4.54794257436` | `stage0b_baselines_and_3seed.json` | `part2_3seed_main_table.fam3.blown_petersen_qplib_bqp_n250.summary.gw_gap_closed_pct_mean` |
| Table F.1 | `sk_spin_glass_bqp_n40 gw_lb` | `-0.8029` | `-0.802929652928` | `fig5_bqp_honest_failure_boundary.csv` | `sk_spin_glass_bqp_n40.gw_lb` |
| Table F.1 | `sk_spin_glass_bqp_n40 cert_lb` | `-0.8651` | `-0.865136226223` | `fig5_bqp_honest_failure_boundary.csv` | `sk_spin_glass_bqp_n40.cert_lb` |
| Table F.1 | `sk_spin_glass_bqp_n40 primal_ub` | `-0.7095` | `-0.709457143619` | `fig5_bqp_honest_failure_boundary.csv` | `sk_spin_glass_bqp_n40.primal_ub` |
| Table F.1 | `sk_spin_glass_bqp_n40 gap` | `1.56e-1` | `0.156127412134` | `fig5_bqp_honest_failure_boundary.csv` | `sk_spin_glass_bqp_n40.duality_gap` |
| Table F.1 | `sk_spin_glass_bqp_n40 gw_closed` | `-66.6` | `-66.5506615305` | `fig5_bqp_honest_failure_boundary.csv` | `sk_spin_glass_bqp_n40.gw_gap_closed_pct` |
| Table F.1 | `sk_spin_glass_bqp_n60 gw_lb` | `-0.8665` | `-0.86653329216` | `fig5_bqp_honest_failure_boundary.csv` | `sk_spin_glass_bqp_n60.gw_lb` |
| Table F.1 | `sk_spin_glass_bqp_n60 cert_lb` | `-0.9602` | `-0.960187713439` | `fig5_bqp_honest_failure_boundary.csv` | `sk_spin_glass_bqp_n60.cert_lb` |
| Table F.1 | `sk_spin_glass_bqp_n60 primal_ub` | `-0.7567` | `-0.756745786137` | `fig5_bqp_honest_failure_boundary.csv` | `sk_spin_glass_bqp_n60.primal_ub` |
| Table F.1 | `sk_spin_glass_bqp_n60 gap` | `1.91e-1` | `0.191315988267` | `fig5_bqp_honest_failure_boundary.csv` | `sk_spin_glass_bqp_n60.duality_gap` |
| Table F.1 | `sk_spin_glass_bqp_n60 gw_closed` | `-85.3` | `-85.3051723937` | `fig5_bqp_honest_failure_boundary.csv` | `sk_spin_glass_bqp_n60.gw_gap_closed_pct` |
| Table F.1 | `coupled_c5_field_bqp_n60 gw_lb` | `-0.8733` | `-0.873268039054` | `fig5_bqp_honest_failure_boundary.csv` | `coupled_c5_field_bqp_n60.gw_lb` |
| Table F.1 | `coupled_c5_field_bqp_n60 cert_lb` | `-1.1203` | `-1.12030391295` | `fig5_bqp_honest_failure_boundary.csv` | `coupled_c5_field_bqp_n60.cert_lb` |
| Table F.1 | `coupled_c5_field_bqp_n60 primal_ub` | `-0.6771` | `-0.67713337323` | `fig5_bqp_honest_failure_boundary.csv` | `coupled_c5_field_bqp_n60.primal_ub` |
| Table F.1 | `coupled_c5_field_bqp_n60 gap` | `4.06e-1` | `0.405669830392` | `fig5_bqp_honest_failure_boundary.csv` | `coupled_c5_field_bqp_n60.duality_gap` |
| Table F.1 | `coupled_c5_field_bqp_n60 gw_closed` | `-126.0` | `-125.952173143` | `fig5_bqp_honest_failure_boundary.csv` | `coupled_c5_field_bqp_n60.gw_gap_closed_pct` |
| Table F.2 | `Fam1_300 s=101 time` | `274.79` | `274.785803319` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=101.time_s` |
| Table F.2 | `Fam1_300 s=101 gap` | `6.13e-3` | `0.0061314240643` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=101.duality_gap` |
| Table F.2 | `Fam1_300 s=101 unf%` | `95.82` | `95.8173479767` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=101.unfolding_gap_closed_pct` |
| Table F.2 | `Fam1_300 s=101 VRAM` | `13.34` | `13.3381781578` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=101.peak_vram_gb` |
| Table F.2 | `Fam1_300 s=101 ker` | `3.4e-11` | `3.44340970864e-11` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=101.best_kernel_res` |
| Table F.2 | `Fam1_300 s=202 time` | `156.05` | `156.047183763` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=202.time_s` |
| Table F.2 | `Fam1_300 s=202 gap` | `1.95e-8` | `1.95010419169e-08` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=202.duality_gap` |
| Table F.2 | `Fam1_300 s=202 unf%` | `100.00` | `99.9999994041` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=202.unfolding_gap_closed_pct` |
| Table F.2 | `Fam1_300 s=202 VRAM` | `13.31` | `13.3052744865` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=202.peak_vram_gb` |
| Table F.2 | `Fam1_300 s=202 ker` | `4.4e-12` | `4.39391699044e-12` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=202.best_kernel_res` |
| Table F.2 | `Fam1_300 s=303 time` | `221.35` | `221.353864512` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=303.time_s` |
| Table F.2 | `Fam1_300 s=303 gap` | `6.06e-6` | `6.06418627795e-06` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=303.duality_gap` |
| Table F.2 | `Fam1_300 s=303 unf%` | `99.996` | `99.9958167512` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=303.unfolding_gap_closed_pct` |
| Table F.2 | `Fam1_300 s=303 VRAM` | `13.33` | `13.3321866989` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=303.peak_vram_gb` |
| Table F.2 | `Fam1_300 s=303 ker` | `2.9e-11` | `2.91346146477e-11` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=303.best_kernel_res` |
| Table F.2 | `Fam1_300 s=404 time` | `81.09` | `81.09256195` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=404.time_s` |
| Table F.2 | `Fam1_300 s=404 gap` | `3.20e-7` | `3.19788938999e-07` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=404.duality_gap` |
| Table F.2 | `Fam1_300 s=404 unf%` | `100.00` | `99.9999000775` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=404.unfolding_gap_closed_pct` |
| Table F.2 | `Fam1_300 s=404 VRAM` | `13.32` | `13.3151493073` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=404.peak_vram_gb` |
| Table F.2 | `Fam1_300 s=404 ker` | `1.2e-13` | `1.24666013215e-13` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=404.best_kernel_res` |
| Table F.2 | `Fam1_300 s=505 time` | `68.49` | `68.4904242875` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=505.time_s` |
| Table F.2 | `Fam1_300 s=505 gap` | `1.43e-6` | `1.42550560835e-06` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=505.duality_gap` |
| Table F.2 | `Fam1_300 s=505 unf%` | `99.999` | `99.9986477737` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=505.unfolding_gap_closed_pct` |
| Table F.2 | `Fam1_300 s=505 VRAM` | `13.32` | `13.3220977783` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=505.peak_vram_gb` |
| Table F.2 | `Fam1_300 s=505 ker` | `1.1e-13` | `1.09555590349e-13` | `tier2_block2_5seed_confirm.json` | `fam1.multi_spike_n300.seed=505.best_kernel_res` |
| Table F.2 | `MNIST200_wd2e4 s=101 acc` | `95.93` | `95.93` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=101.test_acc*100` |
| Table F.2 | `MNIST200_wd2e4 s=101 time` | `26.08` | `26.081599392` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=101.time_s` |
| Table F.2 | `MNIST200_wd2e4 s=101 gap` | `2.96e-6` | `2.96057229649e-06` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=101.duality_gap` |
| Table F.2 | `MNIST200_wd2e4 s=101 tighter` | `1.35` | `1.34816602776` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=101.lipschitz_tighter_than_unfolding_x` |
| Table F.2 | `MNIST200_wd2e4 s=101 VRAM` | `3.02` | `3.02039527893` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=101.peak_vram_gb` |
| Table F.2 | `MNIST200_wd2e4 s=101 ker` | `1.5e-9` | `1.45205886154e-09` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=101.best_kernel_res` |
| Table F.2 | `MNIST200_wd2e4 s=202 acc` | `95.69` | `95.69` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=202.test_acc*100` |
| Table F.2 | `MNIST200_wd2e4 s=202 time` | `24.53` | `24.5299751833` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=202.time_s` |
| Table F.2 | `MNIST200_wd2e4 s=202 gap` | `3.44e-6` | `3.44059379749e-06` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=202.duality_gap` |
| Table F.2 | `MNIST200_wd2e4 s=202 tighter` | `1.34` | `1.34480314114` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=202.lipschitz_tighter_than_unfolding_x` |
| Table F.2 | `MNIST200_wd2e4 s=202 VRAM` | `3.02` | `3.02009344101` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=202.peak_vram_gb` |
| Table F.2 | `MNIST200_wd2e4 s=202 ker` | `2.6e-9` | `2.62329648687e-09` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=202.best_kernel_res` |
| Table F.2 | `MNIST200_wd2e4 s=303 acc` | `95.58` | `95.58` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=303.test_acc*100` |
| Table F.2 | `MNIST200_wd2e4 s=303 time` | `11.69` | `11.6909389691` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=303.time_s` |
| Table F.2 | `MNIST200_wd2e4 s=303 gap` | `2.16e-6` | `2.15786396289e-06` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=303.duality_gap` |
| Table F.2 | `MNIST200_wd2e4 s=303 tighter` | `1.20` | `1.20169434366` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=303.lipschitz_tighter_than_unfolding_x` |
| Table F.2 | `MNIST200_wd2e4 s=303 VRAM` | `3.02` | `3.0185174942` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=303.peak_vram_gb` |
| Table F.2 | `MNIST200_wd2e4 s=303 ker` | `5.7e-10` | `5.74834688575e-10` | `tier2_block3_real_ml_and_lanczos.json` | `mnist_n200.seed=303.best_kernel_res` |
| Table F.2 | `MNIST200_wd0 s=101 acc` | `96.63` | `96.63` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=101.test_acc*100` |
| Table F.2 | `MNIST200_wd0 s=101 time` | `32.98` | `32.9843945885` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=101.time_s` |
| Table F.2 | `MNIST200_wd0 s=101 gap` | `2.19e-6` | `2.1879013763e-06` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=101.duality_gap` |
| Table F.2 | `MNIST200_wd0 s=101 tighter` | `1.41` | `1.41316991088` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=101.geodesic_lipschitz_tighter_than_unfolding_x` |
| Table F.2 | `MNIST200_wd0 s=101 VRAM` | `3.03` | `3.02619075775` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=101.peak_vram_gb` |
| Table F.2 | `MNIST200_wd0 s=101 ker` | `1.0e-8` | `1.02132920241e-08` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=101.best_kernel_res` |
| Table F.2 | `MNIST200_wd0 s=202 acc` | `96.59` | `96.59` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=202.test_acc*100` |
| Table F.2 | `MNIST200_wd0 s=202 time` | `81.70` | `81.6950593721` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=202.time_s` |
| Table F.2 | `MNIST200_wd0 s=202 gap` | `1.02e-4` | `0.000102170389678` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=202.duality_gap` |
| Table F.2 | `MNIST200_wd0 s=202 tighter` | `1.39` | `1.38748407562` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=202.geodesic_lipschitz_tighter_than_unfolding_x` |
| Table F.2 | `MNIST200_wd0 s=202 VRAM` | `3.05` | `3.05174446106` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=202.peak_vram_gb` |
| Table F.2 | `MNIST200_wd0 s=202 ker` | `1.2e-8` | `1.23015839692e-08` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=202.best_kernel_res` |
| Table F.2 | `MNIST200_wd0 s=303 acc` | `96.43` | `96.43` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=303.test_acc*100` |
| Table F.2 | `MNIST200_wd0 s=303 time` | `58.68` | `58.6797953993` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=303.time_s` |
| Table F.2 | `MNIST200_wd0 s=303 gap` | `1.94e-5` | `1.94328292702e-05` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=303.duality_gap` |
| Table F.2 | `MNIST200_wd0 s=303 tighter` | `1.45` | `1.45259578896` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=303.geodesic_lipschitz_tighter_than_unfolding_x` |
| Table F.2 | `MNIST200_wd0 s=303 VRAM` | `3.04` | `3.03889226913` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=303.peak_vram_gb` |
| Table F.2 | `MNIST200_wd0 s=303 ker` | `1.3e-8` | `1.344764668e-08` | `tier2_block4_fairness_patch.json` | `a3_wd0.seed=303.best_kernel_res` |
