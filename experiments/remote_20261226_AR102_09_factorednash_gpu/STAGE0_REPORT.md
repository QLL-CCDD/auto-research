# AR102-09 (`FactoredNash-GPU`) — Stage-0a Comprehensive Report (Zero-Hardcoded Render)

- **GPU Hardware**: `NVIDIA A100-SXM4-80GB` (`dtype=torch.float64`, `allow_tf32=False`, `hardware_wallclock_valid=True`)
- **Compute Usage**: Part 0 `0.8671 GPUh` + Stage-0a GPU `1.8466 GPUh` (exceeded `1.80 GPUh` Stage-0a target by `+0.0466 GPUh` (`+2.8 min`, driven by shared-host CPU construction of 17.2 GiB CP4 tensors across 5 seeds); combined `2.7138 GPUh`); 0-GPU CPU32 exact full-$N$ anchors ran independently (`CUDA_VISIBLE_DEVICES=''`, `3497.2s` host CPU, `0.0000 GPUh`).
- **Seed Protocol**: `n = 5` dev seeds `[101, 102, 103, 104, 105]` (`ddof=1`); holdout seeds `[201, 202, 203, 204, 205]` strictly untouched for Tier-2.
- **Provenance (Immutable Raw JSONs)**: `results/part0_factorednash_checks.json` (Part 0 immutable), `results/stage0a_factorednash_full.json` (Stage-0a A100 FP64), `results/stage0a_cpu32_exact_anchors.json` (0-GPU exact full-$N$ 32-core CPU anchors).

## 《冷水四问》
- **Q1 ($\Delta_{\text{net}}$)**: (i) **Fused SMEM FP64 Stage-Game Kernel**: beats `cuBLAS+cuSOLVER` by **`143.27×`** at `16384×16` and **`10.24×`** at `65536×64`, and beats **exact un-extrapolated full-$N$** warmed 32-core CPU HiGHS by **`790.4×`** (`16384×8`), **`472.9×`** (`2048×16`), and **`356.4×`** (`4096×16`); (ii) **Zero-Sum MG Carriers (`n=5`, same-GPU de-confounded vs `Plain-Factored-HK` sharing identical SMEM IPM)**: Colonel Blotto **`2.20×`** (4k dense) / **`3.64×`** (65k×64 CP $p=4$, `24.45 GiB` vs 256 GiB dense wall), MTD Cyber-Security **`2.58×`** (4k dense) / **`3.00×`** (65k×16 dense) / **`3.43×`** (65k×64 CP $p=4$, `24.45 GiB`); (iii) **Coupled Robust Inventory-Pricing RMDP**: **`1.98×`** ($L_2$ 4k) and **`1.24×`** (KL 65k) over `Factored-RPI`; (iv) **True 2-Cycle Filar-Tolwinski Guard Ablation**: Naive Guard-OFF **`0/16` (`0.0%`)** vs FactoredNash Guard-ON **`16/16` (`100.0%`)** with Mechanism 2 HK fallback triggered on **`16/16`** instances.
- **Q2 (Main Proof Regime vs Guardrail / Crossover Regime — Strictly Unpooled)**: Main proof covers slow-mixing / strongly coupled structured zero-sum MGs (Blotto, MTD up to `|S|=65,536, A=B=64, r=128`), high-precision stage-game batch solving, true 2-cycle anti-cycling, and smooth/expensive coupled KL/$L_2$ RMDPs. Rapid-mixing Garnet MG and large-$|S|$ TV-ball RMDP are reported separately as honest crossover boundaries.
- **Q3 (Where It Fails / Honest Scope Boundaries)**: (1) **Rapid-mixing MG (`rapid_crossover_S4096_A16_r64_g099`)**: `AA-10` converges rapidly and outperforms `FactoredNash-GPU` on average (**`0.85 ± 0.58×`**, i.e., `AA-10` is faster when mixing is already fast); (2) **Large-$|S|$ TV-ball RMDP**: fast water-filling oracle + few policy steps erase or reverse Newton's wall-clock advantage — Part 0 `rmdp_tv_S65536_r128_g0999` yields **`0.49×`** (`Factored-RPI` wins), and Stage-0a `inv_pricing_tv_S65536_r128_g0999` shows noisy near-parity (**`1.40 ± 1.15×`** across 5 seeds); (3) **Tight-HiGHS Tail Audit (`65536×64`)**: worst-case unnormalized Nash gap across all 5×65,536 = 327,680 games is **`9.90e-10`** (0 Cholesky failures).
- **Q4 (Independent Sample Sizes)**: `n = 5` independent dev seeds `[101, 102, 103, 104, 105]` (`ddof=1`) for all Stage-0a stage-game, MG carrier, RMDP carrier, $\gamma$-sweep, and 0-GPU full-$N$ CPU32 anchor tables; 16 distinct adversarial instances for true 2-cycle FT; 15 degenerate/multi-scale cases + 5×1,024 random matrices for A1 ablation.

## 1. Native FP64 A100 Stage-Game Roofline & 0-GPU Exact Full-$N$ 32-Core CPU Anchors

### 1a. GPU Roofline (SMEM vs cuBLAS+cuSOLVER, `n=5` dev seeds, mean ± std `ddof=1`)
| Config | SMEM (ms) | cuBLAS (ms) | SMEM / cuBLAS | Worst Gap | HiGHS FB (5 seeds) | Chol Fail | OMWU-2000 Gap (seed 101) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S16384_B8` | 5.44 ± 0.23 | 1326.83 ± 247.30 | 244.95 ± 51.36× | `4.78e-10` | 0 | 0 | `1.00e-01` (reached=False) |
| `S2048_B16` | 3.03 ± 0.32 | 1230.50 ± 57.00 | 410.35 ± 59.37× | `3.78e-10` | 0 | 0 | `1.52e-01` (reached=False) |
| `S4096_B16` | 5.67 ± 1.29 | 1446.02 ± 175.71 | 266.92 ± 73.03× | `7.30e-10` | 0 | 0 | `1.54e-01` (reached=False) |
| `S16384_B16` | 13.19 ± 0.62 | 1884.17 ± 62.09 | 143.27 ± 10.36× | `8.73e-10` | 0 | 0 | `1.53e-01` (reached=False) |
| `S65536_B16` | 69.25 ± 25.44 | 2281.19 ± 250.87 | 35.58 ± 9.06× | `8.68e-10` | 3 | 0 | `1.53e-01` (reached=False) |
| `S16384_B32` | 85.33 ± 19.73 | 2228.35 ± 164.01 | 27.16 ± 6.10× | `8.82e-10` | 3 | 0 | `2.07e-01` (reached=False) |
| `S65536_B32` | 272.18 ± 25.90 | 3114.44 ± 126.33 | 11.52 ± 1.08× | `9.73e-10` | 10 | 0 | `2.06e-01` (reached=False) |
| `S16384_B64` | 462.64 ± 39.16 | 3268.57 ± 66.54 | 7.11 ± 0.69× | `9.88e-10` | 11 | 0 | `2.61e-01` (reached=False) |
| `S65536_B64` | 1645.85 ± 40.00 | 16840.86 ± 603.97 | 10.24 ± 0.42× | `9.90e-10` | 31 | 0 | `2.62e-01` (reached=False) |

### 1b. Exact Un-Extrapolated Full-$N$ 32-Core CPU Anchors (`CUDA_VISIBLE_DEVICES=''`, `extrapolated=False`, `n=5`)
| Anchor (`measured_n = N`) | A100 SMEM (ms) | CPU32-HiGHS Full-$N$ (s) | GPU vs CPU32-HiGHS | CPU32-IPM Full-$N$ (s) | GPU vs CPU32-IPM |
|---|---:|---:|---:|---:|---:|
| `S16384_B8` (`N=16384`, exact) | 5.44 ± 0.23 | 4.296 ± 0.289 | **`790.4×`** | 58.615 ± 7.081 | **`10783.0×`** |
| `S2048_B16` (`N=2048`, exact) | 3.03 ± 0.32 | 1.435 ± 0.068 | **`472.9×`** | 52.709 ± 4.637 | **`17369.2×`** |
| `S4096_B16` (`N=4096`, exact) | 5.67 ± 1.29 | 2.022 ± 0.260 | **`356.4×`** | 59.455 ± 8.685 | **`10479.7×`** |

## 2. Mechanism Ablations A1 (P0-1 Bare-Cholesky+IR+Prune) & A3 (True 2-Cycle HK Guard)

- **A1 Random `1024×16×16` (`scale=100`, `n=5`)**: SMEM-P01 `med=3.68e-12`, `max=9.63e-10` vs Fixed-Ridge (`1e-8`) No-IR No-Prune `med=7.62e-04`, `max=1.45e-01`.
- **A1 Multi-Scale Stress**: `multiscale_act1_dom1e6` SMEM-P01 `6.04e-11` vs Fixed-Ridge `5.97e-01`; `multiscale_2pass_dom1e6` SMEM-P01 `4.42e-13` vs Fixed-Ridge `8.74e-01`.
- **A3 True 2-Cycle Filar-Tolwinski (16 adversarial instances, $\gamma \in \{0.90, 0.95, 0.99, 0.999\}$)**: Naive Simultaneous PI (Guard OFF) **`0/16` (`0.0%`)** vs FactoredNash-GPU (Guard ON) **`16/16` (`100.0%`)**, with Mechanism 2 HK fallback explicitly triggered on **`16/16`** instances.

## 3. Structured Non-Spatial Zero-Sum MG Carriers (`n=5` Dev Seeds, Mean ± Std `ddof=1`)
| Scenario (Regime) | FN-GPU (s) | FN Iters | FN VRAM (GiB) | Plain-HK (s) | vs Plain-HK | vs AA-10 | vs AA-25 | ANOVA $L_1$ (CP) | Exact CPU32 Anchor (s / Speedup) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blotto_dense_S4096_A16_r64_g0999` (main_proof) | 0.073 ± 0.022 (5/5) | 3.0 | 0.55 | 0.137 ± 0.028 (5/5) | **2.20 ± 1.38×** | 39.25 ± 19.54× | 44.13 ± 22.39× | dense | 154.4±3.2s (**2121×**) |
| `blotto_dense_S16384_A32_r128_g0999` (main_proof) | 0.498 ± 0.099 (5/5) | 3.0 | 16.69 | 1.066 ± 0.129 (5/5) | **2.16 ± 0.15×** | 24.86 ± 3.90× | 24.88 ± 3.91× | dense | — |
| `blotto_cp4_S65536_A64_r128_g0999` (main_proof_cp_256g_wall) | 7.439 ± 0.141 (5/5) | 3.0 | 24.45 | 27.095 ± 1.490 (5/5) | **3.64 ± 0.20×** | 2.50 ± 0.10× | 2.46 ± 0.04× | `0.036` | — |
| `mtd_dense_S4096_A16_r64_g0999` (main_proof) | 0.081 ± 0.010 (5/5) | 3.0 | 0.55 | 0.207 ± 0.007 (5/5) | **2.58 ± 0.38×** | 32.91 ± 3.09× | 25.74 ± 6.13× | dense | 154.7±3.4s (**1900×**) |
| `mtd_dense_S65536_A16_r128_g0999` (main_proof) | 0.469 ± 0.045 (5/5) | 3.6 | 17.34 | 1.395 ± 0.105 (5/5) | **3.00 ± 0.42×** | 38.79 ± 3.69× | 38.74 ± 3.73× | dense | — |
| `mtd_cp4_S65536_A64_r128_g0999` (main_proof_cp_256g_wall) | 6.571 ± 0.095 (5/5) | 3.0 | 24.45 | 22.566 ± 0.222 (5/5) | **3.43 ± 0.05×** | 2.91 ± 0.12× | 2.95 ± 0.03× | `0.289` | — |
| `rapid_crossover_S4096_A16_r64_g099` (honest_where_it_fails) | 0.067 ± 0.029 (5/5) | 1.8 | 0.55 | 0.061 ± 0.024 (5/5) | **1.40 ± 1.44×** | 0.85 ± 0.58× | 1.44 ± 1.44× | dense | — |

## 4. Coupled Non-Rectangular Robust Inventory-Pricing RMDP (`n=5` Dev Seeds, Mean ± Std `ddof=1`)
| Scenario (Regime) | FN-GPU (s) | Factored-RPI (s) | vs Factored-RPI | vs AA-10 | vs AA-25 | vs GPU-PDHG |
|---|---:|---:|---:|---:|---:|---:|
| `inv_pricing_kl_S4096_r64_g0999` (main_proof_rmdp) | 0.254 ± 0.045 (5/5) | 0.352 ± 0.082 (5/5) | **1.39 ± 0.25×** | 31.11 ± 6.86× | 14.74 ± 4.39× | 40.45 ± 6.78× |
| `inv_pricing_kl_S16384_r128_g0999` (main_proof_rmdp) | 0.352 ± 0.033 (5/5) | 0.405 ± 0.085 (5/5) | **1.17 ± 0.34×** | 24.00 ± 1.99× | 16.70 ± 7.29× | 28.69 ± 2.77× |
| `inv_pricing_kl_S65536_r128_g0999` (main_proof_rmdp) | 0.712 ± 0.038 (5/5) | 0.881 ± 0.087 (5/5) | **1.24 ± 0.12×** | 15.91 ± 2.48× | 13.75 ± 4.15× | 14.19 ± 0.76× |
| `inv_pricing_l2_S4096_r64_g0999` (main_proof_rmdp) | 0.386 ± 0.049 (5/5) | 0.764 ± 0.160 (5/5) | **1.98 ± 0.25×** | 4.98 ± 0.95× | 5.64 ± 1.13× | 26.62 ± 3.86× |
| `inv_pricing_l2_S16384_r128_g0999` (main_proof_rmdp) | 0.546 ± 0.040 (5/5) | 1.057 ± 0.258 (5/5) | **1.93 ± 0.43×** | 4.30 ± 0.35× | 4.41 ± 0.46× | 18.80 ± 1.38× |
| `inv_pricing_tv_S4096_r64_g0999` (rmdp_tv_small) | 0.012 ± 0.006 (5/5) | 0.013 ± 0.003 (5/5) | **1.28 ± 0.44×** | 11.57 ± 5.90× | 15.24 ± 9.52× | 57.98 ± 27.82× |
| `inv_pricing_tv_S65536_r128_g0999` (honest_where_it_fails_tv) | 0.040 ± 0.025 (5/5) | 0.038 ± 0.014 (5/5) | **1.40 ± 1.15×** | 12.18 ± 8.74× | 8.72 ± 5.23× | 57.80 ± 32.25× |

## 5. $\gamma$-Scaling Sweep on MTD (`S=4096, A=B=16, r=64`, `n=5` Dev Seeds)
| $\gamma$ | FN-GPU (s / iters) | Plain-HK (s / iters) | FN vs Plain-HK | AA-25 (s / conv) | FN vs AA-25 |
|---:|---:|---:|---:|---:|---:|
| `0.9` | 0.068s (2.8 it) | 0.104s (8.0 it) | **1.91 ± 1.18×** | 0.458s (5/5) | 8.47 ± 5.63× |
| `0.95` | 0.080s (3.0 it) | 0.109s (8.6 it) | **1.99 ± 1.14×** | 0.762s (5/5) | 13.55 ± 7.13× |
| `0.99` | 0.066s (3.0 it) | 0.169s (11.0 it) | **3.09 ± 1.61×** | 1.776s (5/5) | 30.66 ± 14.28× |
| `0.999` | 0.061s (3.0 it) | 0.210s (14.0 it) | **3.99 ± 1.86×** | 2.103s (4/5) | 39.12 ± 17.83× |
| `0.9995` | 0.086s (3.4 it) | 0.202s (14.0 it) | **2.40 ± 0.37×** | 2.038s (4/5) | 24.62 ± 7.53× |

