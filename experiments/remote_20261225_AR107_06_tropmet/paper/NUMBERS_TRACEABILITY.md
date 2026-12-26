# AR107-06 (`TropMET`) Manuscript Numbers Traceability Audit (`G13` / `G41-3`)

Every headline number, main-text claim, figure series, and LaTeX table cell in `paper/` is traced below directly to the locked commit `a8053e2a240f05fe4ab603ee7e064d7deac953a6` (underlying experiment commit `cace32114cecf11e2a382ce1e9232e08f2e966aa`) under `experiments/remote_20261225_AR107_06_tropmet/results/`.
All 12 LaTeX tables (`tab:cclp_main`, `tab:repair_main`, `tab:app_exact`, `tab:app_oom`, `tab:app_16k`, `tab:app_cclp`, `tab:app_rounding`, `tab:app_repair`, `tab:app_hubs`, `tab:app_cpu`, `tab:app_csr`, `tab:app_csr_seeds`) are additionally verified programmatically cell-by-cell by `paper/verify_manuscript_numbers.py` (exact single-rounding check, 0 mismatches).

## 1. Headline Claims & Binary Memory Units Note

> **Binary IEC Unit Precision Note**: Raw JSON records `explicit_csr_fp64_gib_n16384 = 90095.50067138672` GiB and `peak_vram_mib = 26617.072265625` MiB (`26581.75` MiB in Block 1). Converting strictly in binary IEC units ($1\text{ TiB} = 1024\text{ GiB}$, $1\text{ GiB} = 1024\text{ MiB}$) gives **`88.0 TiB`** (`90,096 GiB`) and **`26.0 GiB`** (`26,617 MiB`). Both the converted binary values and exact GiB/MiB raw counts are cited explicitly in the manuscript so zero decimal-vs-binary ambiguity can occur.

| Manuscript Location | Reported Value | Exact Raw Value | Locked Source File & JSON/CSV Path |
|---|---|---|---|
| Abstract, §1, Fig. 1a, App. B | $n=16{,}384$ triangles: $2.20 \times 10^{12}$ | `2198620618752` | `results/fig_data/fig1_scale_vram_oom.csv` (`n=16384`, `implicit_triangles`) |
| Abstract, §1, Fig. 1a, App. B | Explicit FP64 CSR at $n=2{,}000$: `163.7 GiB` | `163.6669859290123` | `results/tier2_block1_scale_exact_cpu.json` (`explicit_oom_wall.rows[6].explicit_csr_fp64_gib`) |
| Abstract, §1, Fig. 1a, App. B | Explicit FP64 CSR at $n=16{,}384$: `88.0 TiB` (`90,096 GiB`) | `90095.50067138672` GiB (`87.9839` TiB) | `results/tier2_gate2_summary.json` (`headlines.explicit_csr_fp64_gib_n16384`) |
| Abstract, §1, §4.1, Fig. 1a | TropMET Peak VRAM at $n=16{,}384$: `26.0 GiB` (`26,617 MiB`) | `26617.072265625` MiB (`25.9932` GiB) | `results/tier2_gate2_rework.json` (`metric_20ng_js_l2_16384_organic.tropmet_dual_fista.peak_vram_mib`) |
| §4.1, App. B | Triton throughput at $n=16{,}384$: `2.89 T-trop-ops/s` (`1.52 s` FP32, `1.81 s` FP64) | `2.8886588`, `1522.522 ms`, `1808.257 ms` | `results/unit_verify.json` (`triton_scaling["16384"]`) |
| §4.1, Fig. 1b, Table 2 | $n=16{,}384$ Organic Dual-FISTA: `36.31 s`, gap `3.95e-05` | `36.314213`, `3.95276e-05` | `results/tier2_gate2_summary.json` (`fig1_scale_vram_oom.n16384_organic_vs_real_cupdlpx.tropmet_dual_fista`) |
| Abstract, §4.1, §4.3 | $n=16{,}384$ speedup vs Ruiz+PC / $L_2$-Ruiz: `1.43x` / `2.59x` | `51.8122/36.3142 = 1.4268`, `94.1889/36.3142 = 2.5937` | `results/tier2_gate2_summary.json` (`headlines.n16384_organic_speedup_vs_cupdlpx_*`) |
| Abstract, §4.3, Fig. 3a | `20NG-JS-l2 8k` organic speedup Dual-FISTA vs Ruiz+PC: `1.94x` | `12.977146 / 6.692712 = 1.9390` | `results/tier2_gate2_summary.json` (`fig3_metric_repair_organic_vs_hub.table_a_pure_organic["20NG-JS-l2 8k (organic)"]`) |
| §4.3, Fig. 3a, Table 2 | `20NG-JS-l2 8k` 12-hub speedup TropMET PDHG vs Ruiz+PC / Unprecond: `1.54x` / `2.80x` | `12.5578/8.1678 = 1.5375`, `22.8351/8.1678 = 2.7957` | `results/tier2_gate2_summary.json` (`fig3_metric_repair_organic_vs_hub.table_b_adversarial_hubs["20NG-JS-l2 8k (hubs=12)"]`) |
| §4.3, Fig. 3a, Table 2 | `PBMC-5k JS-l2 4k` TropMET PDHG vs GPU-PAF (`9.35x`) & vs Ruiz+PC (`3.25s vs 3.03s`) | `30.3929/3.2502 = 9.3512`, `3.2502` vs `3.0276` | `results/tier2_gate2_summary.json` (`fig3_metric_repair_organic_vs_hub.table_a_pure_organic["10x PBMC-5k JS-l2 4k (organic)"]`) |
| Abstract, §4.3, Fig. 3b | Fair multi-core CPU-PAF (Numba FP32) speedups: `42.5x` (32c), `29.1x` (64c), `>27.1x` (PBMC), `80.5x` (hub) | `42.4972`, `29.0958`, `27.0777`, `80.4662` | `results/tier2_gate2_summary.json` (`fig3_metric_repair_organic_vs_hub.fair_cpu_paf_opt_head_to_head`) |
| §4.3 | Calibrated `MetricEmbedding-TA (r=256)` suboptimality: `+120.6% +/- 1.1%` (`532.63 +/- 7.80` vs `241.45`) | `120.5871 +/- 1.1183`, `532.6279 +/- 7.7966`, `241.4523` | `results/tier2_gate2_summary.json` (`fig3_metric_repair_organic_vs_hub.calibrated_metric_embedding`) |
| §4.2 | Unit assert at `dmax=2000`: $L_\infty$ Ruiz `min_dc=1.0, min_dr=1.0`; Ruiz+PC `0.0224`; $L_2$-Ruiz `0.0735` | `1.0, 1.0, 0.022361, 0.073541` | `results/tier2_gate2_summary.json` (`a1_preconditioner_unit_assert`) |
| §4.2, Table 1, Fig. 2a | `20NG-CC 8k` 3-seed median wall/gap: TropMET $p{=}1$ `248.54s` (`1.66e-06`) vs Ruiz+PC `262.97s` (`2.81e-06`) vs Unprecond `1.54e-02` (`9321x` gap ratio) vs $L_2$-Ruiz `0.432` | `248.544`, `1.657e-6`, `262.975`, `2.807e-6`, `0.015447`, `9321.23`, `0.432151` | `results/tier2_gate2_summary.json` (`fig2_organic_cclp_3seed["20NG-CC 8k (3-seed, 20-rd polish)"]`) |
| §4.2, Table 1, Fig. 2b | Certified rounding ratios & gains: BSDS `1.010` (`+1.96%/+1.83%`), DBLP `1.029` (`+1.29%/+1.85%`), CIFAR `1.061` (`+1.95%/+1.87%`), Amz-G `1.112/1.113` (`+1.48%/+4.71%`), 20NG (`+0.07%..+0.86%`), Cora `1.331` (`-0.44%/-0.23%`) | Exact means in `fig2_organic_cclp_3seed[*].rounding` | `results/tier2_gate2_summary.json` (`fig2_organic_cclp_3seed[*].rounding`) |
| §3.2, §4.4, Fig. 4a | 3-tier CSR vs Atomic: FP64 error `1.42e-14`, bitwise deterministic `True`, crossover `0.91x/0.96x/0.97x` (sparse/small) -> `1.08x` (4k CC) -> `1.21x` (8k CC) | `1.4211e-14`, `0.9062`, `0.9637`, `0.9675`, `1.0821`, `1.2110` | `results/tier2_gate2_summary.json` (`fig4_atomic_vs_csr_crossover`) & `results/fig_data/fig4_atomic_vs_csr_crossover.csv` |
| §4.4, Fig. 4b | Local Tropical-Closure Lift gains: `20.1x` (CIFAR-SqCos), `68,286x` (20NG-BC-l1 s42), `8.07e6x` (20NG-BC-l1 hub12 3-sd: `4.69e-1 -> 5.81e-8`) | `20.1`, `68286.2`, `8066964.1`, `0.468805`, `5.8114e-08` | `results/fig_data/fig5_local_lift_and_boundaries.csv` |
| §4.5 (Where It Fails) | 70%-missing `l2_miss70_2048` raw violation: `0.346` vs `0.348`; `CIFAR10-SqCos 8k` 120s transient: `1.09e-2` vs `2.00e-2` | `0.345820` vs `0.347764`; `0.010872` vs `0.019985` | `results/stage0a_v2.json` (`test_b_gpu_steelmen.l2_miss70_2048`) & `results/stage0b_proposal_b_closure.json` (`closure2_cifar10_sqcos_natural.cifar10_sqcos_l2_natural_8192`) |
| §4.5, App. C | Per-seed `20NG-CC 8k` atomic vs CSR ($p{=}1/2$): s202 `2.89e-5 vs 9.03e-5`, s303 `2.52e-5 vs 6.23e-5` | `2.8936e-5 vs 9.0270e-5`, `2.5150e-5 vs 6.2254e-5` | `results/tier2_block2_organic_3seed.json` (`cclp_20ng_8192`) |
| App. D | Total compute: `2.895 + 1.689 = 4.584 GPUh`, offline CPU `1218.2 s` | `2.895`, `1.689`, `1218.2` | `results/tier2_gate2_summary.json` (`compute_gpuh`) |

## 2. Figure Generation Provenance
All four vector figures in `paper/figures/` are generated deterministically by `paper/figures/build_figures.py` reading **exclusively** from `results/fig_data/*.csv` and `results/tier2_gate2_summary.json` (zero hardcoded numbers):
1. `fig1_oom_and_scale.pdf` (`fig1_scale_vram_oom.csv` + `tier2_gate2_summary.json`)
2. `fig2_cclp_precond_and_rounding.pdf` (`tier2_gate2_summary.json["fig2_organic_cclp_3seed"]`)
3. `fig3_metric_repair_and_cpu.pdf` (`tier2_gate2_summary.json["fig3_metric_repair_organic_vs_hub"]` + `["fig1_scale_vram_oom"]`)
4. `fig4_csr_and_local_lift.pdf` (`fig4_atomic_vs_csr_crossover.csv` + `fig5_local_lift_and_boundaries.csv`)

## 3. Bibliography Provenance (`G21` / `G36`)
All 36 entries in `paper/references.bib` were live-verified against official arXiv API (`export.arxiv.org`), official PMLR v267 (`proceedings.mlr.press/v267/cao25i.html`, correcting an earlier wrong slug `cao25a.html` in `novelty_audit_log.json`), and primary publisher records. Zero fabricated or `arXiv:2612.*` references exist.
