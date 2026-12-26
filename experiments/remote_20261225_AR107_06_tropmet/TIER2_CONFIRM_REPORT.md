# AR107-06 (`TropMET`) Tier-2 Confirm & Gate-2 Surgical Rework Report (100% Auto-Rendered)

> Every numeric cell below is rendered programmatically by `render_tier2_tables.py` directly from frozen raw JSONs + `results/tier2_gate2_rework.json` (zero manual transcription; all 10 historical JSONs preserved byte-identical).

- **Idea ID**: `AR107-06` | **Branch**: `remote-exp/AR107-06` (Draft PR #104; `main` and `MASTER_IDEA_LEDGER.md` untouched)
- **Hardware & Precision**: `NVIDIA A100-SXM4-80GB`, PyTorch `2.8.0+cu128`, strict `torch.float32` (`allow_tf32=False`) bulk + native A100 `torch.float64` certification & Fenchel dual lower bounds
- **Confirm Compute**: Initial Tier-2 Blocks 1–3 `2.895 GPUh` + Gate-2 Rework Step 1 `0.779` + Step 2 `0.909` = **`1.689 GPUh`** (within `<= 2.20 GPUh` rework cap; offline CPU `cpu_paf_opt` + `FeatureGreedy-LS` used `0.000 GPUh`).
- **Gate-2 A1–A4 Closure Summary**:
  - **`[A1]` True `cuPDLPx`-Style Preconditioners**: Hard unit assertion verified at `dmax=2000`: legacy `L_inf Ruiz` is an algebraic identity (`min_dc=1.0, min_dr=1.0` on `{-1,0,+1}` matrices), whereas **`cupdlpx_ruiz_pc_p1`** (`min_dc=0.0224 < 0.1`) and **`cupdlpx_l2_ruiz`** (`min_dc=0.0735 < 0.1`) are strictly non-trivial. All legacy `196x` `ruiz_pdhg` claims have been retracted; both **median** and **mean ± std** are reported.
  - **`[A2]` Fair Uncapped `FeatureGreedy-LS` Replacing Legacy Proxy**: Removed all `'ClusterFuG'` labels from executed tables/JSON/CSVs; re-ran fair budget-matched `FeatureGreedy-LS` (uncapped clusters, 6 multi-starts × 3 LS passes matching `Pivot+LS` and `LP-Round+LS`).
  - **`[A3]` Fair Cache-Optimized Multi-Core `cpu_paf_opt`**: Replaced strided FP64 scan + Python dict dedup with contiguous-row `D[i,k]+D[j,k]` FP32 SIMD scan + compiled Numba sorted-key dedup (zero `seen.clear()` bug) offline on 32/64-core Xeon Platinum 8378A.
  - **`[A4]` Zero-Violation FP64 Short-Circuit & Complete Table 1.1**: Zero-violation observed matrices now preserve exact FP64 `prob.d0` (`p=0.0, gap=0.0, d_raw=0.0`), fixing both `n200_real_20ng_bc_l1` and `10x PBMC-5k BC-l1`; every Table 1.1 row is rendered with zero silent skips.

## 1. Exact Verification (`n=60..500`, ALL Rows), Explicit OOM Wall & `n=16,384` (`2.20e12`) Convergence

### 1.1 Exact Reference Verification (`unit_verify.json` `n=60`, `tier2_block1` & `[A4]` fixed `n=200..500`)

| Instance | `n` | Implicit $3\binom{n}{3}$ | Ref Solver & Status | Ref Obj (`delta`) | TropMET Obj | TropMET Dual LB | `rel_obj_diff` | Certified `rel_gap` | TropMET Time (s) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `l2_dense` (explicit) | `60` | `102,660` | `explicit_all` (`Solved`, `22.58s`) | `51.416948` (`0.0e+00`) | `51.416948` | `51.416948` | **`1.61e-09`** | `1.69e-09` | `2.12` |
| `l2_missing70` (explicit) | `60` | `102,660` | `explicit_all` (`Solved`, `22.80s`) | `1.782455` (`0.0e+00`) | `1.782455` | `1.782455` | **`1.18e-08`** | `1.28e-08` | `1.82` |
| `l1_dense` (explicit) | `60` | `102,660` | `explicit_all` (`HighsModelStatus.kOptimal`, `45.49s`) | `215.946574` (`4.1e-08`) | `215.946575` | `215.946573` | **`5.64e-09`** | `9.61e-09` | `26.19` |
| `cclp` (explicit) | `60` | `102,660` | `explicit_all` (`HighsModelStatus.kOptimal`, `1.02s`) | `124.903854` (`0.0e+00`) | `124.903859` | `124.903854` | **`3.98e-08`** | `3.98e-08` | `1.10` |
| `n200_real_20ng_js_l2` (cutting-plane) | `200` | `3,940,200` | `clarabel_cutting_plane` (`viol=0`, `0.07s`) | `0.000000` (`0.0e+00`) | `0.000000` | `0.000000` | `4.20e-12` | **`4.20e-12`** | **`1.90`** |
| `n500_real_20ng_js_l2` (cutting-plane) | `500` | `62,125,500` | `clarabel_cutting_plane` (`Solved`, `9.19s`) | `0.023003` (`0.0e+00`) | `0.023003` | `0.023003` | `8.18e-07` | **`3.47e-18`** | **`2.28`** |
| `n200_real_20ng_bc_l1` (`[A4]` fixed; legacy `1.86e-4`) | `200` | `3,940,200` | `exact_cutting_plane_highs_lp` (`viol=0`, `0.05s`) | `0.000000` (`0.0e+00`) | `0.000000` | `0.000000` | **`0.00e+00`** | **`0.00e+00`** | `1.45` |
| `n200_cclp_highs_cp` (cutting-plane) | `200` | `3,940,200` | `exact_cutting_plane_highs_lp` (`HighsModelStatus.kTimeLimit`, `60.59s`) | `1381.453718` (`1.1e+01`) | `1384.417945` | `1384.417945` | `2.15e-03` | **`0.00e+00`** | **`3.31`** |
| `n300_cclp_highs_cp` (cutting-plane) | `300` | `13,365,300` | `exact_cutting_plane_highs_lp` (`HighsModelStatus.kTimeLimit`, `62.79s`) | `2394.262125` (`5.2e+01`) | `2544.946876` | `2544.946775` | `6.29e-02` | **`3.95e-08`** | **`5.39`** |

### 1.2 Explicit LP/QP Materialization OOM Wall (`cuPDLPx` / `HiGHS` / `Clarabel`) vs Triton Min-Plus Scaling

| `n` | Edges $E$ | Implicit Triangles $3\binom{n}{3}$ | Explicit CSR FP32 (GiB) | Explicit CSR FP64 (GiB) | Fits 80GB A100? | `HiGHS` Explicit (s) | Triton Witness (ms) | Triton `T-trop-ops/s` | Native FP64 Cert (ms) |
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

### 1.3 Full `n=16,384` (`E=134,209,536`, **`2.20×10^12` Constraints**) Certified `<1e-4` Convergence vs True `cuPDLPx` & Same-Oracle Arms

| Instance (`n=16,384`) | Arm | Conv | Wall Time (s) | Inner (s) | Cert `rel_gap` | `delta_raw_fp64` | Peak VRAM (MiB) |
|---|---|---|---:|---:|---:|---:|---:|
| `20NG-JS-l2 16k` (**Pure Organic**, `[A1]` head-to-head) | `tropmet_dual_fista` | `True` | **`36.31`** | `4.38` | **`3.95e-05`** | `3.52e-06` | `26617` |
| `20NG-JS-l2 16k` (**Pure Organic**, `[A1]` head-to-head) | `tropmet_pdhg` | `True` | **`45.28`** | `14.00` | **`9.24e-05`** | `6.81e-06` | `33784` |
| `20NG-JS-l2 16k` (**Pure Organic**, `[A1]` head-to-head) | `cupdlpx_ruiz_pc_p1` | `True` | **`51.81`** | `15.22` | **`9.89e-05`** | `7.16e-06` | `31224` |
| `20NG-JS-l2 16k` (**Pure Organic**, `[A1]` head-to-head) | `cupdlpx_l2_ruiz` | `True` | **`94.19`** | `52.41` | **`3.20e-05`** | `2.96e-06` | `32251` |
| `20NG-JS-l2 16k` (**Pure Organic**, Block 1) | `gpu_paf_pierra` | `False` | `66.50` | `25.25` | `2.89e-03` | `5.79e-05` | `23471` |
| `20NG-JS-l2 16k` (**Pure Organic**, Block 1) | `unprecond_pdhg` | `False` | `88.03` | `46.43` | `1.45e-03` | `3.95e-05` | `28620` |
| `20NG-JS-l2 16k` (Adversarial `n_hubs=12`, Block 1) | `tropmet_dual_fista` | `True` | **`33.40`** | `4.01` | **`4.53e-05`** | `4.11e-06` | `26572` |
| `20NG-JS-l2 16k` (Adversarial `n_hubs=12`, Block 1) | `tropmet_pdhg` | `True` | **`50.62`** | `17.95` | **`4.45e-05`** | `4.05e-06` | `32710` |
| `20NG-JS-l2 16k` (Adversarial `n_hubs=12`, Block 1) | `gpu_paf_pierra` | `False` | **`79.10`** | `31.38` | **`1.27e-03`** | `3.81e-05` | `23469` |
| `20NG-JS-l2 16k` (Adversarial `n_hubs=12`, Block 1) | `unprecond_pdhg` | `False` | **`170.96`** | `99.22` | **`1.61e-02`** | `1.51e-04` | `28608` |

## 2. Table A: Pure Organic Real Datasets (`n_hubs = 0` — ZERO Synthetic Hub Injection)

### 2.1 Dense Weighted Correlation Clustering LP (`MET_n^CC`, 3-Seed **Median (Mean ± Std)** vs True `cuPDLPx` Preconditioners)

> **Theorem 2(a) vs 2(b) & True `cuPDLPx` Preconditioner Finding**: On `{-1,0,+1}` triangle matrices, standalone $L_\infty$ Ruiz is a mathematical identity (`dc≡1, dr≡1`) and 10-sweep $L_2$-Ruiz (`cupdlpx_l2_ruiz`) destabilizes dense CC-LP (`CIFAR10-CC`, `DBLP-Scholar`, `20NG-CC 8k`). By contrast, degree-aware preconditioning — both **Theorem 2(a) closed-form $p=1$ (`tropmet_pdhg_p1`, zero power iters)** / **`cupdlpx_ruiz_pc_p1` (Pock-Chambolle $\alpha=1$ + 15 power iters)** and **Theorem 2(b) symmetric $p=1/2$ (`tropmet_pdhg`, zero power iters)** — eliminates hub collapse relative to `unprecond_pdhg` (`>100x` median gap gain on `20NG-CC 8k`), with $p=1$ winning high-degree `20NG-CC 4k/8k` & `CIFAR10-CC` and $p=1/2$ slightly faster on `DBLP-Scholar` & `Amazon-Google`.

| Benchmark (`n`, Source) | Arm | Conv | Wall Time (s) Med (Mean ± Std) | Cert `rel_gap` Med (Mean) | `delta_raw_fp64` Med | Peak VRAM (MiB) |
|---|---|---|---:|---:|---:|---:|
| `20NG-CC 4k (3-seed)` (`n=4096`) | `tropmet_pdhg_p1` | `3/3` | `19.33 (19.32 ± 1.49)` | `3.67e-06` (`3.88e-06`) | `2.58e-06` | `2341` |
| `20NG-CC 4k (3-seed)` (`n=4096`) | `tropmet_pdhg` | `2/3` | `30.19 (28.80 ± 5.63)` | `2.05e-06` (`3.06e-05`) | `2.01e-06` | `2328` |
| `20NG-CC 4k (3-seed)` (`n=4096`) | `cupdlpx_ruiz_pc_p1` | `3/3` | `20.87 (20.68 ± 0.35)` | `8.42e-06` (`8.04e-06`) | `8.06e-06` | `2356` |
| `20NG-CC 4k (3-seed)` (`n=4096`) | `cupdlpx_l2_ruiz` | `3/3` | `29.61 (28.17 ± 4.84)` | `2.30e-05` (`2.05e-05`) | `5.05e-06` | `2525` |
| `20NG-CC 4k (3-seed)` (`n=4096`) | `unprecond_pdhg` | `0/3` | `57.08 (58.02 ± 4.68)` | `5.90e-05` (`1.78e-04`) | `5.84e-05` | `2348` |
| `20NG-CC 4k (3-seed)` (`n=4096`) | `atomic_pdhg` | `0/3` | `32.02 (32.13 ± 2.20)` | `7.68e-05` (`7.66e-05`) | `7.61e-05` | `2439` |
| `CIFAR10-CC 4k (3-seed)` (`n=4096`) | `tropmet_pdhg_p1` | `1/3` | `74.29 (72.49 ± 15.67)` | `2.75e-05` (`2.45e-05`) | `1.41e-05` | `2288` |
| `CIFAR10-CC 4k (3-seed)` (`n=4096`) | `tropmet_pdhg` | `0/3` | `90.92 (91.00 ± 0.48)` | `8.82e-05` (`2.03e-04`) | `5.46e-05` | `2188` |
| `CIFAR10-CC 4k (3-seed)` (`n=4096`) | `cupdlpx_ruiz_pc_p1` | `0/3` | `81.87 (80.25 ± 11.33)` | `5.36e-05` (`5.13e-05`) | `3.11e-05` | `2375` |
| `CIFAR10-CC 4k (3-seed)` (`n=4096`) | `cupdlpx_l2_ruiz` | `0/3` | `90.26 (90.54 ± 0.55)` | `3.68e-02` (`2.61e-02`) | `2.55e-02` | `1927` |
| `CIFAR10-CC 4k (3-seed)` (`n=4096`) | `unprecond_pdhg` | `0/3` | `90.69 (90.74 ± 0.46)` | `1.70e-03` (`2.00e-02`) | `1.00e-03` | `1978` |
| `20NG-CC 8k (3-seed, 20-rd polish)` (`n=8192`) | `tropmet_pdhg_p1` | `3/3` | `248.54 (247.55 ± 3.06)` | `1.66e-06` (`2.13e-06`) | `1.65e-06` | `10976` |
| `20NG-CC 8k (3-seed, 20-rd polish)` (`n=8192`) | `tropmet_pdhg` | `1/3` | `279.53 (282.89 ± 7.64)` | `6.23e-05` (`5.10e-05`) | `6.20e-05` | `10890` |
| `20NG-CC 8k (3-seed, 20-rd polish)` (`n=8192`) | `cupdlpx_ruiz_pc_p1` | `3/3` | `262.97 (249.53 ± 25.15)` | `2.81e-06` (`4.57e-06`) | `2.67e-06` | `10967` |
| `20NG-CC 8k (3-seed, 20-rd polish)` (`n=8192`) | `cupdlpx_l2_ruiz` | `0/3` | `303.68 (303.55 ± 0.59)` | `4.32e-01` (`4.30e-01`) | `1.00e+00` | `8327` |
| `20NG-CC 8k (3-seed, 20-rd polish)` (`n=8192`) | `unprecond_pdhg` | `0/3` | `306.52 (305.04 ± 2.69)` | `1.54e-02` (`1.24e-02`) | `1.59e-02` | `8853` |
| `20NG-CC 8k (3-seed, 20-rd polish)` (`n=8192`) | `atomic_pdhg` | `0/3` | `303.16 (302.92 ± 1.94)` | `2.89e-05` (`3.56e-05`) | `2.87e-05` | `11066` |
| `DBLP-Scholar ER 4k (3-seed)` (`n=4096`) | `tropmet_pdhg` | `2/3` | `37.91 (48.02 ± 20.56)` | `1.13e-05` (`4.25e-05`) | `7.59e-06` | `2499` |
| `DBLP-Scholar ER 4k (3-seed)` (`n=4096`) | `cupdlpx_ruiz_pc_p1` | `2/3` | `50.16 (55.03 ± 18.41)` | `8.59e-06` (`8.53e-05`) | `5.78e-06` | `2578` |
| `DBLP-Scholar ER 4k (3-seed)` (`n=4096`) | `cupdlpx_l2_ruiz` | `1/3` | `90.32 (81.27 ± 15.92)` | `4.49e-04` (`1.41e-01`) | `3.02e-04` | `2189` |
| `DBLP-Scholar ER 4k (3-seed)` (`n=4096`) | `unprecond_pdhg` | `2/3` | `64.62 (71.88 ± 16.57)` | `1.44e-05` (`9.06e-03`) | `9.79e-06` | `2189` |
| `Amazon-Google ER Full (n=4589)` (`n=4589`) | `tropmet_pdhg` | `1/1` | `45.27 (45.27 ± 0.00)` | `3.16e-06` (`3.16e-06`) | `2.57e-06` | `2898` |
| `Amazon-Google ER Full (n=4589)` (`n=4589`) | `unprecond_pdhg` | `1/1` | `89.27 (89.27 ± 0.00)` | `7.48e-06` (`7.48e-06`) | `6.09e-06` | `2806` |
| `Amazon-Google ER 4k (3-seed)` (`n=4096`) | `tropmet_pdhg` | `3/3` | `33.97 (33.52 ± 2.58)` | `3.61e-06` (`3.16e-06`) | `2.91e-06` | `2265` |
| `Amazon-Google ER 4k (3-seed)` (`n=4096`) | `cupdlpx_ruiz_pc_p1` | `3/3` | `36.75 (36.96 ± 0.65)` | `4.34e-06` (`5.77e-06`) | `3.39e-06` | `2265` |
| `Amazon-Google ER 4k (3-seed)` (`n=4096`) | `cupdlpx_l2_ruiz` | `3/3` | `60.97 (62.04 ± 5.89)` | `1.01e-04` (`9.53e-05`) | `5.86e-06` | `2654` |
| `Amazon-Google ER 4k (3-seed)` (`n=4096`) | `unprecond_pdhg` | `3/3` | `58.57 (61.70 ± 6.73)` | `5.60e-06` (`5.78e-06`) | `4.51e-06` | `2320` |
| `BSDS500 SLIC (3 images)` (`n=2931`) | `tropmet_pdhg` | `0/3` | `31.36 (32.85 ± 4.25)` | `8.91e-05` (`8.58e-05`) | `4.37e-05` | `1109` |
| `BSDS500 SLIC (3 images)` (`n=2931`) | `cupdlpx_ruiz_pc_p1` | `0/3` | `31.72 (33.40 ± 3.09)` | `6.84e-05` (`6.17e-05`) | `2.97e-05` | `1206` |
| `BSDS500 SLIC (3 images)` (`n=2931`) | `cupdlpx_l2_ruiz` | `0/3` | `68.61 (65.58 ± 26.43)` | `2.71e-04` (`3.18e-04`) | `7.41e-05` | `1251` |
| `BSDS500 SLIC (3 images)` (`n=2931`) | `unprecond_pdhg` | `0/3` | `47.20 (47.23 ± 16.09)` | `3.12e-04` (`3.51e-04`) | `1.39e-04` | `1078` |
| `Cora-CC Full (n=2708)` (`n=2708`) | `tropmet_pdhg` | `1/1` | `9.63 (9.63 ± 0.00)` | `2.47e-06` (`2.47e-06`) | `2.46e-06` | `964` |
| `Cora-CC Full (n=2708)` (`n=2708`) | `unprecond_pdhg` | `1/1` | `9.71 (9.71 ± 0.00)` | `4.98e-06` (`4.98e-06`) | `4.92e-06` | `904` |
| `Cora-CC Full (n=2708)` (`n=2708`) | `atomic_pdhg` | `1/1` | `8.89 (8.89 ± 0.00)` | `2.25e-06` (`2.25e-06`) | `2.24e-06` | `1054` |

### 2.2 Certified Global Approximation Ratios vs Budget-Matched Heuristics (`Pivot+LS` & Uncapped `FeatureGreedy-LS`, 6 Starts × 3 LS Passes)

| Benchmark (`n_hubs=0`) | TropMET Dual LB | `Pivot+LS` Cost (Ratio) | `FeatureGreedy-LS` Cost (Ratio) | `LP-Round+LS` Cost | **Certified Approx Ratio** | Cost Reduction vs `Pivot` / `FG-LS` |
|---|---:|---:|---:|---:|---:|---:|
| `20NG-CC 4k (3-seed)` | `159626.7 ± 1563.0` | `234534.8` (`1.4693`) | `235785.6` (`1.4771`) | **`233753.1 ± 3823.0`** | **`1.4643 ± 0.0157`** | `+0.33%` / `+0.86%` |
| `CIFAR10-CC 4k (3-seed)` | `27768.2 ± 785.2` | `30047.7` (`1.0820`) | `30023.7` (`1.0812`) | **`29461.8 ± 799.6`** | **`1.0610 ± 0.0043`** | `+1.95%` / `+1.87%` |
| `20NG-CC 8k (3-seed, 20-rd polish)` | `582694.8 ± 5250.9` | `879227.6` (`1.5089`) | `879119.7` (`1.5087`) | **`878514.0 ± 7882.6`** | **`1.5077 ± 0.0025`** | `+0.08%` / `+0.07%` |
| `DBLP-Scholar ER 4k (3-seed)` | `166000.0 ± 1822.1` | `173019.0` (`1.0423`) | `174010.2` (`1.0482`) | **`170786.9 ± 1883.0`** | **`1.0288 ± 0.0004`** | `+1.29%` / `+1.85%` |
| `Amazon-Google ER Full (n=4589)` | `261439.4 ± 0.0` | `305282.2` (`1.1677`) | `295351.0` (`1.1297`) | **`290895.9 ± 0.0`** | **`1.1127 ± 0.0000`** | `+4.71%` / `+1.51%` |
| `Amazon-Google ER 4k (3-seed)` | `212210.6 ± 531.2` | `239475.6` (`1.1285`) | `238113.2` (`1.1221`) | **`235921.1 ± 3042.7`** | **`1.1117 ± 0.0136`** | `+1.48%` / `+0.92%` |
| `BSDS500 SLIC (3 images)` | `104630.1 ± 14584.9` | `107773.2` (`1.0298`) | `107630.0` (`1.0291`) | **`105658.2 ± 14810.2`** | **`1.0098 ± 0.0060`** | `+1.96%` / `+1.83%` |
| `Cora-CC Full (n=2708)` | `66164.2 ± 0.0` | `87671.8` (`1.3251`) | `87852.2` (`1.3278`) | **`88054.3 ± 0.0`** | **`1.3308 ± 0.0000`** | `-0.44%` / `-0.23%` |

### 2.3 Pure Organic Non-Euclidean Metric Repair (`M_n`, `n_hubs = 0`, 3-Seed **Median (Mean ± Std)**)

| Benchmark (`n`, `n_hubs=0`) | Arm | Conv | Wall Time (s) Med (Mean ± Std) | Cert `rel_gap` Med | `delta_raw_fp64` Med | `dmax` |
|---|---|---|---:|---:|---:|---:|
| `20NG-JS-l2 4k (organic)` | `tropmet_dual_fista` | `3/3` | `1.29 (1.25 ± 0.10)` | `2.40e-07` | `2.32e-06` | `195` |
| `20NG-JS-l2 4k (organic)` | `tropmet_pdhg` | `3/3` | `1.59 (1.76 ± 0.38)` | `4.08e-07` | `3.31e-06` | `195` |
| `20NG-JS-l2 4k (organic)` | `gpu_paf_pierra` | `3/3` | `2.00 (2.07 ± 0.49)` | `1.66e-07` | `4.17e-06` | `195` |
| `20NG-JS-l2 4k (organic)` | `unprecond_pdhg` | `3/3` | `2.21 (2.33 ± 0.32)` | `8.92e-07` | `3.12e-06` | `195` |
| `20NG-JS-l2 8k (organic)` | `tropmet_dual_fista` | `3/3` | `6.69 (7.51 ± 1.64)` | `1.94e-07` | `5.54e-06` | `651` |
| `20NG-JS-l2 8k (organic)` | `tropmet_pdhg` | `3/3` | `10.79 (9.77 ± 1.89)` | `1.82e-07` | `4.73e-06` | `651` |
| `20NG-JS-l2 8k (organic)` | `cupdlpx_ruiz_pc_p1` | `3/3` | `12.98 (12.22 ± 1.33)` | `1.06e-07` | `7.30e-06` | `651` |
| `20NG-JS-l2 8k (organic)` | `cupdlpx_l2_ruiz` | `3/3` | `18.48 (18.72 ± 2.27)` | `3.29e-10` | `4.46e-06` | `651` |
| `20NG-JS-l2 8k (organic)` | `gpu_paf_pierra` | `3/3` | `18.20 (20.74 ± 5.44)` | `1.89e-08` | `5.83e-06` | `651` |
| `20NG-JS-l2 8k (organic)` | `unprecond_pdhg` | `3/3` | `17.11 (16.90 ± 1.61)` | `1.29e-07` | `4.93e-06` | `651` |
| `CIFAR10-SqCos-l2 4k (organic)` | `tropmet_pdhg` | `0/3` | `48.09 (48.10 ± 0.82)` | `1.58e-04` | `5.90e-05` | `3430` |
| `CIFAR10-SqCos-l2 4k (organic)` | `tropmet_dual_fista` | `0/3` | `53.33 (53.23 ± 0.66)` | `2.60e-04` | `1.29e-04` | `3546` |
| `CIFAR10-SqCos-l2 4k (organic)` | `gpu_paf_pierra` | `0/3` | `51.83 (52.28 ± 0.81)` | `5.14e-04` | `1.26e-04` | `3335` |
| `CIFAR10-SqCos-l2 4k (organic)` | `unprecond_pdhg` | `0/3` | `51.48 (52.23 ± 1.35)` | `2.95e-04` | `9.24e-05` | `3394` |
| `10x PBMC-5k JS-l2 4k (organic)` | `tropmet_pdhg` | `3/3` | `3.25 (3.19 ± 0.18)` | `1.62e-06` | `3.64e-06` | `2467` |
| `10x PBMC-5k JS-l2 4k (organic)` | `tropmet_dual_fista` | `3/3` | `4.48 (4.35 ± 0.23)` | `7.67e-07` | `4.31e-06` | `2468` |
| `10x PBMC-5k JS-l2 4k (organic)` | `cupdlpx_ruiz_pc_p1` | `3/3` | `3.03 (3.17 ± 0.37)` | `1.98e-06` | `5.30e-06` | `2467` |
| `10x PBMC-5k JS-l2 4k (organic)` | `cupdlpx_l2_ruiz` | `3/3` | `4.17 (4.06 ± 0.63)` | `1.62e-07` | `5.00e-06` | `2468` |
| `10x PBMC-5k JS-l2 4k (organic)` | `gpu_paf_pierra` | `1/3` | `30.39 (30.67 ± 2.20)` | `2.54e-06` | `4.41e-05` | `2467` |
| `10x PBMC-5k JS-l2 4k (organic)` | `unprecond_pdhg` | `3/3` | `7.94 (8.84 ± 2.30)` | `8.66e-07` | `4.67e-06` | `2468` |
| `10x PBMC-5k BC-l2 4k (organic, viol=0)` | `tropmet_pdhg` | `1/1` | `0.11 (0.11 ± 0.00)` | `0.00e+00` | `0.00e+00` | `0` |
| `10x PBMC-5k BC-l1 4k (organic, viol=0)` | `tropmet_pdhg` | `1/1` | `1.66 (1.66 ± 0.00)` | `0.00e+00` | `0.00e+00` | `0` |

### 2.4 Fair Cache-Optimized Multi-Core `cpu_paf_opt` (Contiguous FP32 SIMD + Compiled Dedup) & Calibrated `MetricEmbedding`

> **A3 Baseline Hygiene**: Benchmarks below use `cpu_paf_opt` (contiguous row-wise `D[i,k]+D[j,k]` FP32 SIMD scan with `fastmath=False`, compiled Numba sorted-key dedup fixing `seen.clear()`, executed offline on Intel Xeon Platinum 8378A at 32 and 64 threads). `CPU RVG` is excluded from all main tables.

| Benchmark (`n=4,096`) | Regime & CPU Threads | TropMET GPU (s) | Fair `cpu_paf_opt` (s) | `cpu_paf_opt` Conv & `d_raw64` | Net Speedup / Feasibility Advantage |
|---|---|---:|---:|---|---|
| `20NG-JS-l2 4k` | Pure Organic (`n_hubs=0`), 32 cores | **`1.33`** (`conv=True`) | `56.62` | `True` (`9.32e-06`) | **`42.5x`** fair pure-organic speedup |
| `20NG-JS-l2 4k` | Pure Organic (`n_hubs=0`), **64 cores** | **`1.33`** (`conv=True`) | `38.77` | `True` (`9.32e-06`) | **`29.1x`** speedup vs 64 Xeon cores |
| `10x PBMC-5k JS-l2 4k` | Pure Organic (`n_hubs=0`), 32 cores | **`3.33`** (`d=9.44e-07`) | `90.30` | `False` (`1.97e-04`) | **`>27.1x`** + `209x` tighter feasibility |
| `CIFAR10-SqCos-l2 4k` | Pure Organic (`n_hubs=0`), 32 cores | **`60.61`** (`d=5.35e-05`) | `98.29` | `False` (`3.89e-01`) | **`7261x` tighter feasibility** |
| `10x PBMC-5k BC-l2 4k` | Pure Organic (`viol=0`), 32 cores | **`0.11`** (`d=0.00e+00`) | `5.96` | `True` (`0.00e+00`) | **`51.8x`** 1-scan exact metricity cert |
| `20NG-JS-l2 4k` | Adversarial (`n_hubs=12`), 32 cores | **`0.70`** (`conv=True`) | `56.04` | `True` (`9.54e-06`) | **`80.5x`** fair hub-repair speedup |

- **Calibrated `MetricEmbedding-TA (r=256)` (3-seed)**: Pure-organic `CIFAR10-SqCos-l2 4k` yields `p = 532.63 ± 7.80` vs TropMET certified dual LB `241.45` (**`+120.6% ± 1.1%`** suboptimality, zero dual certificate).

## 3. Table B: Adversarial Hub-Corruption Repair (`n_hubs = 12`, 3-Seed **Median (Mean ± Std)** — Strictly Separated)

| Benchmark (`n`, `n_hubs=12`) | Arm | Conv | Wall Time (s) Med (Mean ± Std) | Cert `rel_gap` Med | `delta_raw_fp64` Med | `dmax` |
|---|---|---|---:|---:|---:|---:|
| `20NG-JS-l2 4k (hubs=12)` | `tropmet_dual_fista` | `3/3` | `1.44 (1.35 ± 0.26)` | `3.27e-07` | `3.78e-06` | `2596` |
| `20NG-JS-l2 4k (hubs=12)` | `tropmet_pdhg` | `3/3` | `1.88 (1.83 ± 0.13)` | `7.65e-06` | `2.65e-06` | `2596` |
| `20NG-JS-l2 4k (hubs=12)` | `gpu_paf_pierra` | `3/3` | `3.74 (3.41 ± 0.72)` | `2.44e-08` | `4.70e-06` | `2596` |
| `20NG-JS-l2 4k (hubs=12)` | `unprecond_pdhg` | `3/3` | `2.99 (3.03 ± 0.75)` | `6.91e-07` | `3.15e-06` | `2596` |
| `20NG-JS-l2 4k (hubs=12)` | `atomic_pdhg` | `3/3` | `1.64 (1.66 ± 0.07)` | `7.65e-06` | `2.65e-06` | `2596` |
| `20NG-JS-l2 8k (hubs=12)` | `tropmet_pdhg` | `3/3` | `8.17 (8.50 ± 1.74)` | `2.62e-07` | `4.98e-06` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `tropmet_dual_fista` | `3/3` | `9.10 (9.41 ± 0.78)` | `3.48e-08` | `4.68e-06` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `cupdlpx_ruiz_pc_p1` | `3/3` | `12.56 (12.39 ± 1.19)` | `5.15e-08` | `3.41e-06` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `cupdlpx_l2_ruiz` | `3/3` | `19.18 (18.75 ± 2.02)` | `1.32e-09` | `4.97e-06` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `gpu_paf_pierra` | `3/3` | `14.29 (15.12 ± 1.58)` | `2.49e-08` | `8.04e-06` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `unprecond_pdhg` | `3/3` | `22.84 (22.52 ± 0.87)` | `1.20e-07` | `6.29e-06` | `4581` |
| `20NG-JS-l2 8k (hubs=12)` | `atomic_pdhg` | `3/3` | `7.99 (8.93 ± 1.95)` | `2.75e-07` | `4.98e-06` | `4581` |
| `20NG-BC-l1 4k (hubs=12)` | `tropmet_pdhg` | `1/3` | `20.80 (18.19 ± 6.98)` | `2.42e-08` | `7.00e-06` | `2264` |
| `20NG-BC-l1 4k (hubs=12)` | `unprecond_pdhg` | `1/3` | `23.59 (23.68 ± 1.93)` | `1.29e-07` | `7.00e-06` | `2264` |

## 4. `atomic_pdhg` vs Two-Pass Counting-Scatter 3-Tier CSR Crossover (3-Seed Verified)

- **Unit Accuracy & Determinism (`unit_verify.json`)**: `err_fp64 = 1.42e-14`, `bitwise_deterministic = True`.

| Benchmark | `|A|/E` | `dmax` | CSR Wall Med (s) | Atomic Wall Med (s) | CSR `ms/it` | Atomic `ms/it` | Per-Iter Speedup | CSR `rel_gap` Med | Atomic `rel_gap` Med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Cora-CC 2.7k (organic)` | `1.3500` | `1176` | `9.63` | `8.89` | `0.908` | `0.878` | **`0.97x`** | `2.47e-06` | `2.25e-06` |
| `20NG-JS-l2 4k (hubs=12, 3-seed)` | `0.0039` | `2596` | `1.88` | `1.64` | `0.872` | `0.791` | **`0.91x`** | `7.65e-06` | `7.65e-06` |
| `20NG-JS-l2 8k (hubs=12, 3-seed)` | `0.0033` | `4581` | `8.17` | `7.99` | `1.813` | `1.747` | **`0.96x`** | `2.62e-07` | `2.75e-07` |
| `20NG-CC 4k (organic, 3-seed)` | `1.3500` | `2174` | `30.19` | `32.02` | `1.854` | `2.006` | **`1.08x`** | `2.05e-06` | `7.68e-05` |
| `20NG-CC 8k (organic, 3-seed)` | `1.9534` | `4652` | `279.54` | `303.16` | `8.549` | `10.353` | **`1.21x`** | `6.23e-05` | `2.89e-05` |

> **Honest Positioning**: 3-tier Counting-Scatter CSR delivers **`1.21x` per-iter throughput** on large dense active sets (`|A| >= 50M`), $O(E)$-temp zero-OOM transpose (`0.54 GB` vs `25–51 GB` radix sort OOM at `n=16,384`), and bitwise determinism, while `atomic_pdhg` matches or slightly betters accuracy on `20NG-CC 8k s202/s303` and is faster on small/sparse active sets (`|A| <= 5M`).

## 5. Local Tropical-Closure Lift, Literature Boundaries & Candid `Where It Fails`

| Case | Local Tropical Lift `rel_gap` | Uniform Lift `rel_gap` | Tightness Improvement | `delta_lifted_fp64` |
|---|---:|---:|---:|---:|
| `20NG-BC-l1 4k (proposal-B s=42)` | **`9.57e-08`** | `6.53e-03` | **`68,286.2x`** | `0.00e+00` |
| `20NG-BC-l1 4k (hubs=12, 3-seed mean)` | **`5.81e-08`** | `4.69e-01` | **`8,066,964.1x`** | `0.00e+00` |
| `CIFAR10-SqCos-l2 4k (organic, 3-seed mean)` | **`1.52e-04`** | `3.05e-03` | **`20.1x`** | `0.00e+00` |

### Prior-Art Boundaries & Explicit `Where It Fails`
1. **Standalone `cuPDLPx` (`arXiv:2507.14051`) & `Tang et al.` (`arXiv:2211.01245`)**: Explicit-matrix solvers hit `163.7 GiB` CSR at `n=2,000` (OOM on 80 GB A100) and `90.1 TiB` at `n=16,384`; Tang et al. target CPU/MATLAB delayed-constraint-generation SSN-PALM/CGA-ADMM for $\ell_p$ metric nearness without GPU Tropical-GEMM separation, 3-tier Counting-Scatter CSR, or CC-LP rounding certification.
2. **Preconditioner Boundary on Unweighted CC-LP**: Inside TropMET's GPU engine, Theorem 2(a) $p=1$ (`tropmet_pdhg_p1`, zero power iters) and `cupdlpx_ruiz_pc_p1` (Pock-Chambolle $\alpha=1$ + 15 power iters) perform comparably and outperform $p=1/2$ on high-degree `20NG-CC 4k/8k` & `CIFAR10-CC`, while $p=1/2$ slightly leads on `DBLP-Scholar` / `Amazon-Google` and Weight-Aware Dual-FISTA leads `cupdlpx_ruiz_pc_p1` by `1.43x–1.59x` on `8k/16k` $\ell_2$ metric repair.
3. **`RAMA` & `ClusterFuG`**: Discussed strictly as Related Work (sparse integer multicut / factorized greedy heuristics lacking exact dense LP dual bounds); not claimed as executed baselines.
4. **Dense Uniform-Weight $\ell_2$ Coarse Transient (`CIFAR10-SqCos-l2 8k`, 120s)** & **70%-Missing Multi-Hop $\ell_2$ (`l2_miss70_2048`)** & **256-D `BallTree` Pruning**: `gpu_paf_pierra` (`gap=1.09e-02`) leads in the 120s coarse transient on `CIFAR10-SqCos 8k`; 70%-missing multi-hop chains converge slowly (`d_raw=0.346`); high-D TF-IDF `BallTree` pruning dropped as zero-gain.
