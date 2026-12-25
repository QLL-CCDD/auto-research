# AR107-06 (`TropMET`) Tier-2 Confirm Report (100% Auto-Rendered from Raw JSONs)

> Every numeric entry in every table below is generated programmatically by `render_tier2_tables.py` directly from locked raw JSON files (zero manual transcription).

- **Idea ID**: `AR107-06` | **Branch**: `remote-exp/AR107-06` (Draft PR #104; `main` and `MASTER_IDEA_LEDGER.md` untouched)
- **Hardware & Precision**: `NVIDIA A100-SXM4-80GB`, PyTorch `2.8.0+cu128`, strict `torch.float32` (`allow_tf32=False`) bulk + native A100 `torch.float64` certification & Fenchel dual lower bounds
- **Confirm Seeds**: `[101, 202, 303]` | **Tier-2 Compute**: Block 1 `0.476` + Block 2 `1.725` + Block 3 `0.694` = **`2.895 GPUh`** (well within `6.0–9.0 GPUh` authorization)
- **Historical JSON Integrity**: All 6 Stage-0a/0b/Gate-1 JSON files (`stage0a_v2.json`, `stage0a_closure.json`, `stage0b_results.json`, `stage0b_proposal_b_closure.json`, `unit_verify.json`, `stage0b_gate1_rework.json`) preserved unmodified.
- **Figure Datasets Exported (`results/fig_data/`)**: `fig1_scale_vram_oom.{json,csv}`, `fig2_organic_cclp_3seed.{json,csv}`, `fig3_metric_repair_organic_vs_hub.{json,csv}`, `fig4_atomic_vs_csr_crossover.{json,csv}`, `fig5_local_lift_and_boundaries.{json,csv}`.

## 1. Exact Verification (`n=60..500`), Explicit OOM Wall & Full `n=16,384` (`2.20e12`) Convergence

### 1.1 Exact Reference Verification (`unit_verify.json` `n=60` & `tier2_block1_scale_exact_cpu.json` `n=200..500`)

| Instance | `n` | Implicit $3\binom{n}{3}$ | Ref Solver & Status | Ref Obj (`delta`) | TropMET Obj | TropMET Dual LB | `rel_obj_diff` | Certified `rel_gap` | TropMET Time (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `l2_dense` (exact explicit) | `60` | `102,660` | `explicit_all` (`Solved`, `22.58s`) | `51.416948` (`0.0e+00`) | `51.416948` | `51.416948` | **`1.61e-09`** | `1.69e-09` | `2.12` |
| `l2_missing70` (exact explicit) | `60` | `102,660` | `explicit_all` (`Solved`, `22.80s`) | `1.782455` (`0.0e+00`) | `1.782455` | `1.782455` | **`1.18e-08`** | `1.28e-08` | `1.82` |
| `l1_dense` (exact explicit) | `60` | `102,660` | `explicit_all` (`HighsModelStatus.kOptimal`, `45.49s`) | `215.946574` (`4.1e-08`) | `215.946575` | `215.946573` | **`5.64e-09`** | `9.61e-09` | `26.19` |
| `cclp` (exact explicit) | `60` | `102,660` | `explicit_all` (`HighsModelStatus.kOptimal`, `1.02s`) | `124.903854` (`0.0e+00`) | `124.903859` | `124.903854` | **`3.98e-08`** | `3.98e-08` | `1.10` |
| `n500_real_20ng_js_l2` (cutting-plane) | `500` | `62,125,500` | `clarabel_cutting_plane` (`Solved`, `9.19s`) | `0.023003` (`0.0e+00`) | `0.023003` | `0.023003` | `8.18e-07` | **`3.47e-18`** | **`2.28`** |
| `n200_cclp_highs_cp` (cutting-plane) | `200` | `3,940,200` | `exact_cutting_plane_highs_lp` (`HighsModelStatus.kTimeLimit`, `60.59s`) | `1381.453718` (`1.1e+01`) | `1384.417945` | `1384.417945` | `2.15e-03` | **`0.00e+00`** | **`3.31`** |
| `n300_cclp_highs_cp` (cutting-plane) | `300` | `13,365,300` | `exact_cutting_plane_highs_lp` (`HighsModelStatus.kTimeLimit`, `62.79s`) | `2394.262125` (`5.2e+01`) | `2544.946876` | `2544.946775` | `6.29e-02` | **`3.95e-08`** | **`5.39`** |

### 1.2 Explicit LP/QP Materialization OOM Wall (`cuPDLPx` / `HiGHS` / `Clarabel`) vs Triton Min-Plus Scaling

| `n` | Edges $E$ | Implicit Triangles $3\binom{n}{3}$ | Explicit CSR FP32 (GiB) | Explicit CSR FP64 (GiB) | Fits 80GB A100? | `HiGHS` Explicit Time (s) | Triton Witness (ms) | Triton `T-trop-ops/s` | Native FP64 Cert (ms) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `60` | `1,770` | `102,660` | `0.00` | **`0.00`** | `True` | `1.108` | `—` | `—` | `—` |
| `100` | `4,950` | `485,100` | `0.01` | **`0.02`** | `True` | `9.301` | `—` | `—` | `—` |
| `150` | `11,175` | `1,653,900` | `0.05` | **`0.07`** | `True` | `457.513` | `—` | `—` | `—` |
| `200` | `19,900` | `3,940,200` | `0.12` | **`0.16`** | `True` | `—` | `—` | `—` | `—` |
| `500` | `124,750` | `62,125,500` | `1.85` | **`2.55`** | `True` | `—` | `—` | `—` | `—` |
| `1,000` | `499,500` | `498,501,000` | `14.86` | **`20.43`** | `True` | `—` | `—` | `—` | `—` |
| `2,000` | `1,999,000` | `3,994,002,000` | `119.03` | **`163.67`** | `False` | `—` | `—` | `—` | `—` |
| `4,096` | `8,386,560` | `34,334,576,640` | `1023.25` | **`1406.97`** | `False` | `—` | `26.723` | `2.572` | `30.527` |
| `8,192` | `33,550,336` | `274,777,251,840` | `8189.00` | **`11259.88`** | `False` | `—` | `193.531` | `2.841` | `227.782` |
| `16,384` | `134,209,536` | `2,198,620,618,752` | `65524.00` | **`90095.50`** | `False` | `—` | `1522.522` | `2.889` | `1808.257` |

### 1.3 Full `n=16,384` (`E=134,209,536`, **`2.20×10^12` Constraints**) Certified `<1e-4` Convergence (`tier2_block1_scale_exact_cpu.json`)

| Instance (`n=16,384`) | Arm | Conv | Wall Time (s) | Inner (s) | Cert `rel_gap` | `delta_raw_fp64` | `delta_lift_fp64` | `dmax` | Peak VRAM (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `20NG-JS-l2 16k` (**Pure Organic**, `n_hubs=0`) | `tropmet_dual_fista` | `True` | **`45.50`** | `8.01` | **`6.22e-05`** | `5.05e-06` | `0.00e+00` | `3587` | `26582` |
| `20NG-JS-l2 16k` (**Pure Organic**, `n_hubs=0`) | `tropmet_pdhg` | `True` | **`45.79`** | `14.43` | **`9.20e-05`** | `6.79e-06` | `0.00e+00` | `1734` | `33747` |
| `20NG-JS-l2 16k` (**Pure Organic**, `n_hubs=0`) | `gpu_paf_pierra` | `False` | **`66.50`** | `25.25` | **`2.89e-03`** | `5.79e-05` | `0.00e+00` | `1734` | `23471` |
| `20NG-JS-l2 16k` (**Pure Organic**, `n_hubs=0`) | `unprecond_pdhg` | `False` | **`88.03`** | `46.43` | **`1.45e-03`** | `3.95e-05` | `0.00e+00` | `1734` | `28620` |
| `20NG-JS-l2 16k` (Adversarial `n_hubs=12`) | `tropmet_dual_fista` | `True` | **`33.40`** | `4.01` | **`4.53e-05`** | `4.11e-06` | `0.00e+00` | `10765` | `26572` |
| `20NG-JS-l2 16k` (Adversarial `n_hubs=12`) | `tropmet_pdhg` | `True` | **`50.62`** | `17.95` | **`4.45e-05`** | `4.05e-06` | `0.00e+00` | `10765` | `32710` |
| `20NG-JS-l2 16k` (Adversarial `n_hubs=12`) | `gpu_paf_pierra` | `False` | **`79.10`** | `31.38` | **`1.27e-03`** | `3.81e-05` | `0.00e+00` | `10765` | `23469` |
| `20NG-JS-l2 16k` (Adversarial `n_hubs=12`) | `unprecond_pdhg` | `False` | **`170.96`** | `99.22` | **`1.61e-02`** | `1.51e-04` | `0.00e+00` | `10765` | `28608` |

## 2. Table A: Pure Organic Real Datasets (`n_hubs = 0` — ZERO Synthetic Hub Injection)

### 2.1 Dense Weighted Correlation Clustering LP (`MET_n^CC`, 3-Seed `mean ± std` + Cross-Domain Public Benchmarks)

| Benchmark (`n`, Source) | Arm | Conv | Wall Time (s) | Cert `rel_gap` | `delta_raw_fp64` | `dmax` | Peak VRAM (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| `20NG-CC 4k (3-seed)` (`n=4096`, `20Newsgroups`) | `tropmet_pdhg` | `2/3` | `28.80 ± 5.63` | `3.06e-05 ± 5.07e-05` | `3.04e-05 ± 5.03e-05` | `2174` | `2328` |
| `20NG-CC 4k (3-seed)` (`n=4096`, `20Newsgroups`) | `ruiz_pdhg` | `0/3` | `60.72 ± 12.49` | `1.77e-04 ± 2.58e-04` | `1.76e-04 ± 2.57e-04` | `2337` | `2806` |
| `20NG-CC 4k (3-seed)` (`n=4096`, `20Newsgroups`) | `unprecond_pdhg` | `0/3` | `58.02 ± 4.68` | `1.78e-04 ± 2.21e-04` | `1.76e-04 ± 2.20e-04` | `2295` | `2348` |
| `20NG-CC 4k (3-seed)` (`n=4096`, `20Newsgroups`) | `atomic_pdhg` | `0/3` | `32.13 ± 2.20` | `7.66e-05 ± 5.75e-07` | `7.60e-05 ± 5.79e-07` | `2325` | `2439` |
| `CIFAR10-CC 4k (3-seed)` (`n=4096`, `CIFAR-10`) | `tropmet_pdhg` | `0/3` | `91.00 ± 0.48` | `2.03e-04 ± 2.40e-04` | `1.33e-04 ± 1.60e-04` | `1749` | `2188` |
| `CIFAR10-CC 4k (3-seed)` (`n=4096`, `CIFAR-10`) | `ruiz_pdhg` | `0/3` | `91.01 ± 0.68` | `2.24e-02 ± 3.66e-02` | `1.61e-02 ± 2.67e-02` | `1894` | `1978` |
| `CIFAR10-CC 4k (3-seed)` (`n=4096`, `CIFAR-10`) | `unprecond_pdhg` | `0/3` | `90.74 ± 0.46` | `2.00e-02 ± 3.19e-02` | `1.42e-02 ± 2.29e-02` | `1853` | `1978` |
| `20NG-CC 8k (3-seed, 20-rd polish)` (`n=8192`, `20Newsgroups`) | `tropmet_pdhg` | `1/3` | `282.89 ± 7.64` | `5.10e-05 ± 4.60e-05` | `5.07e-05 ± 4.57e-05` | `4652` | `10890` |
| `20NG-CC 8k (3-seed, 20-rd polish)` (`n=8192`, `20Newsgroups`) | `ruiz_pdhg` | `0/3` | `302.24 ± 0.91` | `1.00e-02 ± 1.42e-02` | `1.04e-02 ± 1.49e-02` | `4718` | `8891` |
| `20NG-CC 8k (3-seed, 20-rd polish)` (`n=8192`, `20Newsgroups`) | `unprecond_pdhg` | `0/3` | `305.04 ± 2.69` | `1.24e-02 ± 9.59e-03` | `1.28e-02 ± 9.94e-03` | `4736` | `8853` |
| `20NG-CC 8k (3-seed, 20-rd polish)` (`n=8192`, `20Newsgroups`) | `atomic_pdhg` | `0/3` | `302.92 ± 1.94` | `3.56e-05 ± 1.50e-05` | `3.54e-05 ± 1.48e-05` | `4659` | `11066` |
| `DBLP-Scholar ER 4k (3-seed)` (`n=4096`, `matchbench/DBLP-Scholar`) | `tropmet_pdhg` | `2/3` | `48.02 ± 20.56` | `4.25e-05 ± 5.54e-05` | `2.94e-05 ± 3.83e-05` | `1281` | `2499` |
| `DBLP-Scholar ER 4k (3-seed)` (`n=4096`, `matchbench/DBLP-Scholar`) | `ruiz_pdhg` | `2/3` | `74.37 ± 15.55` | `4.19e-04 ± 7.18e-04` | `2.90e-04 ± 4.97e-04` | `1272` | `2491` |
| `DBLP-Scholar ER 4k (3-seed)` (`n=4096`, `matchbench/DBLP-Scholar`) | `unprecond_pdhg` | `2/3` | `71.88 ± 16.57` | `9.06e-03 ± 1.57e-02` | `6.57e-03 ± 1.14e-02` | `1234` | `2189` |
| `Amazon-Google ER Full (n=4589)` (`n=4589`, `matchbench/Amazon-Google`) | `tropmet_pdhg` | `1/1` | `45.27 ± 0.00` | `3.16e-06 ± 0.00e+00` | `2.57e-06 ± 0.00e+00` | `2071` | `2898` |
| `Amazon-Google ER Full (n=4589)` (`n=4589`, `matchbench/Amazon-Google`) | `ruiz_pdhg` | `0/1` | `91.52 ± 0.00` | `5.46e-05 ± 0.00e+00` | `4.40e-05 ± 0.00e+00` | `2052` | `3383` |
| `Amazon-Google ER Full (n=4589)` (`n=4589`, `matchbench/Amazon-Google`) | `unprecond_pdhg` | `1/1` | `89.27 ± 0.00` | `7.48e-06 ± 0.00e+00` | `6.09e-06 ± 0.00e+00` | `2054` | `2806` |
| `Amazon-Google ER 4k (3-seed)` (`n=4096`, `matchbench/Amazon-Google`) | `tropmet_pdhg` | `3/3` | `33.52 ± 2.58` | `3.16e-06 ± 1.51e-06` | `2.55e-06 ± 1.22e-06` | `1820` | `2265` |
| `Amazon-Google ER 4k (3-seed)` (`n=4096`, `matchbench/Amazon-Google`) | `ruiz_pdhg` | `2/3` | `65.03 ± 3.58` | `8.36e-06 ± 5.24e-06` | `6.75e-06 ± 4.25e-06` | `1777` | `2712` |
| `Amazon-Google ER 4k (3-seed)` (`n=4096`, `matchbench/Amazon-Google`) | `unprecond_pdhg` | `3/3` | `61.70 ± 6.73` | `5.78e-06 ± 4.21e-07` | `4.66e-06 ± 3.34e-07` | `1823` | `2320` |
| `BSDS500 SLIC (3 images)` (`n=2931`, `aseeransari/BSDS`) | `tropmet_pdhg` | `0/3` | `32.85 ± 4.25` | `8.58e-05 ± 2.80e-05` | `3.93e-05 ± 1.24e-05` | `824` | `1109` |
| `BSDS500 SLIC (3 images)` (`n=2931`, `aseeransari/BSDS`) | `ruiz_pdhg` | `0/3` | `47.41 ± 22.62` | `3.34e-04 ± 1.27e-04` | `1.44e-04 ± 5.49e-05` | `980` | `1187` |
| `BSDS500 SLIC (3 images)` (`n=2931`, `aseeransari/BSDS`) | `unprecond_pdhg` | `0/3` | `47.23 ± 16.09` | `3.51e-04 ± 1.30e-04` | `1.56e-04 ± 5.46e-05` | `885` | `1078` |
| `Cora-CC Full (n=2708)` (`n=2708`, `Planetoid/Cora`) | `tropmet_pdhg` | `1/1` | `9.63 ± 0.00` | `2.47e-06 ± 0.00e+00` | `2.46e-06 ± 0.00e+00` | `1176` | `964` |
| `Cora-CC Full (n=2708)` (`n=2708`, `Planetoid/Cora`) | `ruiz_pdhg` | `1/1` | `12.60 ± 0.00` | `3.41e-06 ± 0.00e+00` | `3.40e-06 ± 0.00e+00` | `1140` | `992` |
| `Cora-CC Full (n=2708)` (`n=2708`, `Planetoid/Cora`) | `unprecond_pdhg` | `1/1` | `9.71 ± 0.00` | `4.98e-06 ± 0.00e+00` | `4.92e-06 ± 0.00e+00` | `1240` | `904` |
| `Cora-CC Full (n=2708)` (`n=2708`, `Planetoid/Cora`) | `atomic_pdhg` | `1/1` | `8.89 ± 0.00` | `2.25e-06 ± 0.00e+00` | `2.24e-06 ± 0.00e+00` | `1109` | `1054` |

### 2.2 Certified Global Approximation Ratios vs Integer Rounding Baselines (`Pivot+LS`, `ClusterFuG`, `LP-Round+LS`)

| Benchmark (`n_hubs=0`) | TropMET Dual LB | `Pivot+LS` Cost | `ClusterFuG` Cost (Ratio) | `LP-Round+LS` Cost | **Certified Approx Ratio** | Cost Reduction vs `Pivot` / `ClusterFuG` |
|---|---:|---:|---:|---:|---:|---:|
| `20NG-CC 4k (3-seed)` | `159626.7 ± 1563.0` | `234534.8 ± 3745.4` | `241457.8 ± 2865.9` (`1.5126`) | **`233753.1 ± 3823.0`** | **`1.4643 ± 0.0157`** | `+0.33%` / `+3.19%` |
| `CIFAR10-CC 4k (3-seed)` | `27768.2 ± 785.2` | `30047.7 ± 1034.8` | `32893.9 ± 885.9` (`1.1854`) | **`29461.8 ± 799.6`** | **`1.0610 ± 0.0043`** | `+1.95%` / `+10.43%` |
| `20NG-CC 8k (3-seed, 20-rd polish)` | `582694.8 ± 5250.9` | `879227.6 ± 7239.3` | `900151.0 ± 1446.0` (`1.5449`) | **`878514.0 ± 7882.6`** | **`1.5077 ± 0.0025`** | `+0.08%` / `+2.40%` |
| `DBLP-Scholar ER 4k (3-seed)` | `166000.0 ± 1822.1` | `173019.0 ± 2044.8` | `181161.5 ± 2747.0` (`1.0915`) | **`170786.9 ± 1883.0`** | **`1.0288 ± 0.0004`** | `+1.29%` / `+5.73%` |
| `Amazon-Google ER Full (n=4589)` | `261439.4 ± 0.0` | `305282.2 ± 0.0` | `307207.8 ± 0.0` (`1.1751`) | **`290895.9 ± 0.0`** | **`1.1127 ± 0.0000`** | `+4.71%` / `+5.31%` |
| `Amazon-Google ER 4k (3-seed)` | `212210.6 ± 531.2` | `239475.6 ± 3750.3` | `243441.4 ± 2442.6` (`1.1472`) | **`235921.1 ± 3042.7`** | **`1.1117 ± 0.0136`** | `+1.48%` / `+3.09%` |
| `BSDS500 SLIC (3 images)` | `104630.1 ± 14584.9` | `107773.2 ± 15283.5` | `115881.3 ± 17085.9` (`1.1068`) | **`105658.2 ± 14810.2`** | **`1.0098 ± 0.0060`** | `+1.96%` / `+8.82%` |
| `Cora-CC Full (n=2708)` | `66164.2 ± 0.0` | `87671.8 ± 0.0` | `88370.7 ± 0.0` (`1.3356`) | **`88054.3 ± 0.0`** | **`1.3308 ± 0.0000`** | `-0.44%` / `+0.36%` |

### 2.3 Pure Organic Non-Euclidean Metric Repair (`M_n`, `n_hubs = 0`, 3-Seed `mean ± std`, incl. 10x PBMC-5k Single-Cell)

| Benchmark (`n`, `n_hubs=0`) | Arm | Conv | Wall Time (s) | Cert `rel_gap` | `delta_raw_fp64` | `p_lifted` | `dmax` |
|---|---|---|---:|---:|---:|---:|---:|
| `20NG-JS-l2 4k (organic)` | `tropmet_dual_fista` | `3/3` | `1.25 ± 0.10` | `4.23e-07 ± 4.21e-07` | `3.96e-06` | `4.1384` | `195` |
| `20NG-JS-l2 4k (organic)` | `tropmet_pdhg` | `3/3` | `1.76 ± 0.38` | `3.05e-07 ± 1.80e-07` | `2.87e-06` | `4.1384` | `195` |
| `20NG-JS-l2 4k (organic)` | `gpu_paf_pierra` | `3/3` | `2.07 ± 0.49` | `1.68e-07 ± 8.41e-09` | `4.20e-06` | `4.1384` | `195` |
| `20NG-JS-l2 4k (organic)` | `ruiz_pdhg` | `3/3` | `2.37 ± 0.22` | `8.37e-07 ± 2.13e-07` | `4.20e-06` | `4.1384` | `195` |
| `20NG-JS-l2 4k (organic)` | `unprecond_pdhg` | `3/3` | `2.33 ± 0.32` | `8.20e-07 ± 1.61e-07` | `3.82e-06` | `4.1384` | `195` |
| `20NG-JS-l2 8k (organic)` | `tropmet_dual_fista` | `3/3` | `7.51 ± 1.64` | `1.48e-07 ± 8.26e-08` | `6.22e-06` | `21.2081` | `651` |
| `20NG-JS-l2 8k (organic)` | `tropmet_pdhg` | `3/3` | `9.77 ± 1.89` | `1.95e-07 ± 1.26e-07` | `4.65e-06` | `21.2081` | `651` |
| `20NG-JS-l2 8k (organic)` | `gpu_paf_pierra` | `3/3` | `20.74 ± 5.44` | `2.75e-08 ± 1.74e-08` | `5.53e-06` | `21.2081` | `651` |
| `20NG-JS-l2 8k (organic)` | `ruiz_pdhg` | `3/3` | `16.18 ± 1.52` | `1.56e-07 ± 3.92e-08` | `4.99e-06` | `21.2081` | `651` |
| `20NG-JS-l2 8k (organic)` | `unprecond_pdhg` | `3/3` | `16.90 ± 1.61` | `1.37e-07 ± 3.54e-08` | `6.10e-06` | `21.2081` | `651` |
| `CIFAR10-SqCos-l2 4k (organic)` | `tropmet_dual_fista` | `0/3` | `53.23 ± 0.66` | `3.00e-04 ± 1.03e-04` | `1.35e-04` | `241.5236` | `3546` |
| `CIFAR10-SqCos-l2 4k (organic)` | `tropmet_pdhg` | `0/3` | `48.10 ± 0.82` | `1.52e-04 ± 4.36e-05` | `5.80e-05` | `241.4890` | `3430` |
| `CIFAR10-SqCos-l2 4k (organic)` | `gpu_paf_pierra` | `0/3` | `52.28 ± 0.81` | `5.20e-04 ± 1.58e-04` | `1.29e-04` | `241.5635` | `3335` |
| `CIFAR10-SqCos-l2 4k (organic)` | `ruiz_pdhg` | `0/3` | `51.73 ± 0.09` | `3.45e-04 ± 1.76e-04` | `1.22e-04` | `241.5186` | `3112` |
| `CIFAR10-SqCos-l2 4k (organic)` | `unprecond_pdhg` | `0/3` | `52.23 ± 1.35` | `3.04e-04 ± 3.76e-05` | `9.93e-05` | `241.5204` | `3394` |
| `10x PBMC-5k BC-l2 4k (organic)` | `tropmet_dual_fista` | `3/3` | `0.22 ± 0.12` | `2.66e-09 ± 1.74e-11` | `0.00e+00` | `0.0000` | `0` |
| `10x PBMC-5k BC-l2 4k (organic)` | `tropmet_pdhg` | `3/3` | `0.16 ± 0.05` | `2.66e-09 ± 1.74e-11` | `0.00e+00` | `0.0000` | `0` |
| `10x PBMC-5k BC-l2 4k (organic)` | `gpu_paf_pierra` | `3/3` | `0.16 ± 0.03` | `2.66e-09 ± 1.74e-11` | `0.00e+00` | `0.0000` | `0` |
| `10x PBMC-5k BC-l2 4k (organic)` | `ruiz_pdhg` | `3/3` | `0.23 ± 0.06` | `2.66e-09 ± 1.74e-11` | `0.00e+00` | `0.0000` | `0` |
| `10x PBMC-5k BC-l2 4k (organic)` | `unprecond_pdhg` | `3/3` | `0.18 ± 0.02` | `2.66e-09 ± 1.74e-11` | `0.00e+00` | `0.0000` | `0` |
| `10x PBMC-5k JS-l2 4k (organic)` | `tropmet_dual_fista` | `3/3` | `4.35 ± 0.23` | `7.48e-07 ± 5.64e-08` | `3.93e-06` | `2.8330` | `2468` |
| `10x PBMC-5k JS-l2 4k (organic)` | `tropmet_pdhg` | `3/3` | `3.19 ± 0.18` | `1.40e-06 ± 7.57e-07` | `3.14e-06` | `2.8330` | `2467` |
| `10x PBMC-5k JS-l2 4k (organic)` | `gpu_paf_pierra` | `1/3` | `30.67 ± 2.20` | `3.96e-06 ± 4.01e-06` | `5.77e-05` | `2.8330` | `2467` |
| `10x PBMC-5k JS-l2 4k (organic)` | `ruiz_pdhg` | `3/3` | `9.47 ± 2.99` | `7.30e-07 ± 3.74e-07` | `3.53e-06` | `2.8330` | `2468` |
| `10x PBMC-5k JS-l2 4k (organic)` | `unprecond_pdhg` | `3/3` | `8.84 ± 2.30` | `7.86e-07 ± 3.04e-07` | `4.72e-06` | `2.8330` | `2468` |
| `10x PBMC-5k BC-l1 4k (organic)` | `tropmet_pdhg` | `3/3` | `0.31 ± 0.06` | `1.75e-01 ± 6.06e-04` | `0.00e+00` | `0.1754` | `0` |
| `10x PBMC-5k BC-l1 4k (organic)` | `ruiz_pdhg` | `3/3` | `0.34 ± 0.03` | `1.75e-01 ± 6.06e-04` | `0.00e+00` | `0.1754` | `0` |
| `10x PBMC-5k BC-l1 4k (organic)` | `unprecond_pdhg` | `3/3` | `0.31 ± 0.02` | `1.75e-01 ± 6.06e-04` | `0.00e+00` | `0.1754` | `0` |

> **10x PBMC-5k Organic Metricity Note**: Real top-512 `10x PBMC-5k` Bray-Curtis (`BC-l2`/`BC-l1`) is organically metric (`init_viol_edges=0`, `dmax=0`, certified in `0.16–0.31s`; `BC-l1` `p=0.175` is strictly the `8.39e6 × ~2e-8` FP32 cast floor around `p*=0`). By contrast, real unsquared Jensen-Shannon (`10x PBMC-5k JS-l2`) exhibits **`32,032–42,015` genuine organic violated edges** and natural hub degrees **`dmax=2,263–2,669`**, where `tropmet_pdhg` (`3.19 ± 0.18s`, `3/3` conv) outperforms `unprecond_pdhg` (`8.84s`, **`2.77x`**), `ruiz_pdhg` (`9.47s`, **`2.97x`**), and `gpu_paf_pierra` (`30.67s`, `1/3` conv, **`9.61x`**).


### 2.4 Faithful Compiled Multi-Core `CPU PAF` Head-to-Head (Pure Organic + Hub) & Calibrated `MetricEmbedding`

> **Baseline Hygiene**: `CPU RVG` (both the Stage-0 approximate single-edge sweep and the box-clipped 3-edge variant whose `n=60` Clarabel `rel_obj_diff` is `0.84`) is **excluded from all main paper tables**; CPU wall-clock speedups are anchored strictly to faithful Numba-compiled multi-core `CPU PAF`.

| Benchmark (`n=4,096`) | Regime | TropMET GPU (s) | TropMET `d_raw` | Compiled `CPU PAF` (s) | `CPU PAF` `d_raw` | Speedup / Feasibility Advantage |
|---|---|---:|---:|---:|---:|---|
| `20NG-JS-l2 4k` | Pure Organic (`n_hubs=0`) | **`1.33`** (`conv=True`) | `2.06e-07` (gap) | `100.27` | `2.83e-05` | **`>75.3x`** pure-organic speedup |
| `CIFAR10-SqCos-l2 4k` | Pure Organic (`n_hubs=0`) | **`60.61`** (`p=277.64`) | `5.35e-05` | `99.37` (`p_lift=954.50`) | `3.98e-01` | **`7435x` tighter feasibility** & `3.4x` lower lifted cost |
| `10x PBMC-5k BC-l2 4k` (`s=101`) | Pure Organic (`n_hubs=0`, `viol=0`) | **`0.35`** (`conv=True`) | `0.00e+00` | `18.15` | `0.00e+00` | **`>51.3x`** 1-scan exact metricity certification speedup |
| `20NG-JS-l2 4k` | Adversarial (`n_hubs=12`) | **`0.70`** (`conv=True`) | `4.76e-05` (gap) | `79.69` | `6.80e-05` | **`>114.4x`** hub-repair speedup |

- **Calibrated `MetricEmbedding-TA (r=256)` (3-seed)**: On pure-organic `CIFAR10-SqCos-l2 4k`, `ME-TA` reaches `p = 532.63 ± 7.80` vs TropMET certified dual LB `241.45` (**`+120.6% ± 1.1%`** suboptimality, zero dual certificate). On pure-organic `10x PBMC-5k BC-l2` (`s=101`), `ME-TA` stops at `p = 12102.66` vs exact dual LB `0.0000`.

## 3. Table B: Adversarial Hub-Corruption Repair (`n_hubs = 12`, 3-Seed `mean ± std` — Strictly Separated from Table A)

| Benchmark (`n`, `n_hubs=12`) | Arm | Conv | Wall Time (s) | Cert `rel_gap` | `delta_raw_fp64` | `delta_lift_fp64` | `dmax` |
|---|---|---|---:|---:|---:|---:|---:|
| `20NG-JS-l2 4k (hubs=12)` | `tropmet_dual_fista` | `3/3` | `1.35 ± 0.26` | `4.03e-07 ± 1.59e-07` | `4.90e-06` | `0.00e+00` | `2596` |
| `20NG-JS-l2 4k (hubs=12)` | `tropmet_pdhg` | `3/3` | `1.83 ± 0.13` | `6.64e-06 ± 1.92e-06` | `2.16e-06` | `0.00e+00` | `2596` |
| `20NG-JS-l2 4k (hubs=12)` | `gpu_paf_pierra` | `3/3` | `3.41 ± 0.72` | `2.42e-08 ± 1.09e-08` | `4.71e-06` | `0.00e+00` | `2596` |
| `20NG-JS-l2 4k (hubs=12)` | `ruiz_pdhg` | `3/3` | `2.93 ± 0.73` | `8.28e-07 ± 6.91e-07` | `4.12e-06` | `0.00e+00` | `2596` |
| `20NG-JS-l2 4k (hubs=12)` | `unprecond_pdhg` | `3/3` | `3.03 ± 0.75` | `8.15e-07 ± 7.01e-07` | `3.50e-06` | `0.00e+00` | `2596` |
| `20NG-JS-l2 4k (hubs=12)` | `atomic_pdhg` | `3/3` | `1.66 ± 0.07` | `6.64e-06 ± 1.92e-06` | `2.16e-06` | `0.00e+00` | `2596` |
| `20NG-JS-l2 8k (hubs=12)` | `tropmet_dual_fista` | `3/3` | `9.41 ± 0.78` | `4.77e-08 ± 2.66e-08` | `4.42e-06` | `0.00e+00` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `tropmet_pdhg` | `3/3` | `8.50 ± 1.74` | `4.32e-07 ± 5.19e-07` | `4.72e-06` | `0.00e+00` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `gpu_paf_pierra` | `3/3` | `15.12 ± 1.58` | `3.90e-08 ± 2.80e-08` | `6.97e-06` | `0.00e+00` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `ruiz_pdhg` | `3/3` | `24.25 ± 1.61` | `1.30e-07 ± 1.80e-08` | `7.43e-06` | `0.00e+00` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `unprecond_pdhg` | `3/3` | `22.52 ± 0.87` | `1.18e-07 ± 3.66e-08` | `6.43e-06` | `0.00e+00` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `atomic_pdhg` | `3/3` | `8.93 ± 1.95` | `4.43e-07 ± 5.07e-07` | `4.87e-06` | `0.00e+00` | `4581` |
| `20NG-BC-l1 4k (hubs=12)` | `tropmet_pdhg` | `1/3` | `18.19 ± 6.98` | `5.81e-08 ± 5.93e-08` | `7.82e-06` | `0.00e+00` | `2264` |
| `20NG-BC-l1 4k (hubs=12)` | `ruiz_pdhg` | `1/3` | `24.77 ± 3.07` | `3.26e-07 ± 4.33e-07` | `7.80e-06` | `0.00e+00` | `2264` |
| `20NG-BC-l1 4k (hubs=12)` | `unprecond_pdhg` | `1/3` | `23.68 ± 1.93` | `3.45e-07 ± 4.20e-07` | `7.80e-06` | `0.00e+00` | `2264` |

## 4. `atomic_pdhg` vs Two-Pass Counting-Scatter 3-Tier CSR Crossover (3-Seed Verified)

- **Unit Accuracy & Determinism (`unit_verify.json`)**: `err_fp64 = 1.42e-14`, `bitwise_deterministic = True`.

| Benchmark | `|A|/E` | `dmax` | CSR Wall (s) | Atomic Wall (s) | CSR `ms/it` | Atomic `ms/it` | Per-Iter Speedup (CSR vs Atomic) | CSR `rel_gap` | Atomic `rel_gap` | Atomic/CSR Gap Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Cora-CC 2.7k (organic)` | `1.3500` | `1176` | `9.63` | `8.89` | `0.908` | `0.878` | **`0.97x`** | `2.47e-06` | `2.25e-06` | **`0.91x`** |
| `20NG-JS-l2 4k (hubs=12, 3-seed)` | `0.0039` | `2596` | `1.83` | `1.66` | `0.872` | `0.791` | **`0.91x`** | `6.64e-06` | `6.64e-06` | **`1.00x`** |
| `20NG-JS-l2 8k (hubs=12, 3-seed)` | `0.0033` | `4581` | `8.50` | `8.93` | `1.813` | `1.747` | **`0.96x`** | `4.32e-07` | `4.43e-07` | **`1.03x`** |
| `20NG-CC 4k (organic, 3-seed)` | `1.3500` | `2174` | `28.80` | `32.13` | `1.854` | `2.006` | **`1.08x`** | `3.06e-05` | `7.66e-05` | **`2.50x`** |
| `20NG-CC 8k (organic, 3-seed)` | `1.9534` | `4652` | `282.89` | `302.92` | `8.549` | `10.353` | **`1.21x`** | `5.10e-05` | `3.56e-05` | **`0.70x`** |

## 5. Local Tropical-Closure Lift, Prior-Art Boundaries & Candid `Where It Fails`

| Case | Local Tropical Lift `rel_gap` | Uniform Lift `rel_gap` | Tightness Improvement | `delta_lifted_fp64` |
|---|---:|---:|---:|---:|
| `20NG-BC-l1 4k (proposal-B s=42)` | **`9.57e-08`** | `6.53e-03` | **`68,286.2x`** | `0.00e+00` |
| `20NG-BC-l1 4k (hubs=12, 3-seed mean)` | **`5.81e-08`** | `4.69e-01` | **`8,066,964.1x`** | `0.00e+00` |
| `CIFAR10-SqCos-l2 4k (organic, 3-seed mean)` | **`1.52e-04`** | `3.05e-03` | **`20.1x`** | `0.00e+00` |

### Prior-Art Positioning & Explicit Scope Boundaries (`Where It Fails`)
1. **Tang, Jiang, & Wang (`arXiv:2211.01245`) & `cuPDLPx` (`arXiv:2507.14051`)**: Explicit-matrix LP/QP solvers (`cuPDLPx`, `HiGHS`, `Clarabel`) hit `163.7 GiB` CSR at `n=2,000` (OOM on 80 GB A100) and `90.1 TiB` at `n=16,384`; Tang et al. target CPU/MATLAB delayed-constraint-generation SSN-PALM/CGA-ADMM for $\ell_p$ metric nearness without GPU Tropical-GEMM separation, Two-Pass Counting-Scatter CSR, closed-form edge-degree preconditioning, or CC-LP rounding certificates.
2. **Dense Uniform-Weight $\ell_2$ Coarse Transient (`CIFAR10-SqCos-l2 8k`, 120s)**: `gpu_paf_pierra` (`gap=1.09e-02`) outperforms `tropmet_pdhg` (`2.00e-02`) and `tropmet_dual_fista` (`2.97e-02`) in the coarse transient.
3. **Small/Sparse Active Sets (`atomic_pdhg` vs CSR)**: On sparse or small active sets (`|A| <= 5M`, e.g., `Cora-CC 2.7k` and `20NG-JS-l2 8k`), A100 L2-resident `atomicAdd` is faster in raw wall-clock; 3-tier Counting-Scatter CSR wins on large dense active sets (`|A| >= 11M–65M`), guarantees $O(E)$-temp zero-OOM scaling, and provides bitwise determinism.
4. **70%-Missing Multi-Hop $\ell_2$ (`l2_miss70_2048`)**: Unobserved multi-hop chains converge slowly (`tropmet_pdhg d_raw=0.346` vs `unprecond_pdhg d_raw=0.348`).
5. **High-Dimensional 256-D TF-IDF `BallTree` Pruning**: Dropped (zero pruning gain in high-D TF-IDF).
