# AR106-06 (`Exact-KFS-Cholesky / Exact-EKFS`) Tier-2 / Confirm Report

- **Branch / PR**: `remote-exp/AR106-06` (Draft PR `#120`)
- **Gate 1 Round 3 Locked Anchor**: `5ca5fda94838f7abb2ff0791f0fb32d2ebdc895a` (all 19 Stage-0 historical JSONs, `scope.json`, and `novelty_audit_log.json` verified **0-byte untouched**).
- **Hardware & Precision**: `beijin-4090D-8-node-01` (`NVIDIA GeForce RTX 4090 D`, `torch 2.7.0+cu126`), strict FP32 (`allow_tf32=False`, `cudnn.allow_tf32=False`), scheduled via `a2r` per-GPU queue (`--owner qll-AR106-06 --job_class other`).
- **Tier-2 Total Compute**: **`3.8728 / 4.0000 GPUh`** (`13942.0 s` across 4 parallel/sequential RTX 4090 D jobs: T1 `1.0001`, T2 `1.2779`, T3 `1.2779`, T4 `0.3168` GPUh).
- **G5 Disjoint Holdout Protocol**: Strictly `holdout_seeds = [201, 202, 203, 204, 205]` (0% overlap with development seeds `[42, 101, 102, 103]`), using frozen Stage-0 / B1 interior hyperparameters with zero holdout tuning.

## 1. B1: High-D Spatial Image Steelman & Speed-Accuracy Pareto (`Binarized MNIST D=784, K=64, 12 ep`)
Source: `results/tier2_b1_and_b2_boundaries.json`, `results/stage0c_r3_emp_muon_gate.json`, `results/fig_data/fig2_mnist_k64_speed_accuracy_pareto.csv`.

| Arm | Update Cadence | Seeds | LR | Wall-Clock (s/seed) | Test NLL (nats) | Test BPD | Speedup vs EmpSOAP `t_eig=50` | NaNs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Exact_KFS_Cholesky_tchol1_s101` | `1` | 1 | `0.5` | `45.2s` | `102.5408` | `0.1887` | `2.30×` | `0` |
| `Exact_KFS_Cholesky_tchol5_s101` | `5` | 1 | `0.5` | `41.8s` | `106.6795` | `0.1963` | `2.49×` | `0` |
| `Exact_KFS_Cholesky_tchol10_s101` | `10` | 1 | `0.5` | `40.8s` | `108.4470` | `0.1996` | `2.55×` | `0` |
| `Exact_KFS_Cholesky_tchol1_dev3seeds` | `1` | 3 | `0.5` | `52.8s` | `102.3233` | `0.1883` | `1.97×` | `0` |
| `Uniform_Sphere_Muon_lr3e4_dev3seeds` | `1` | 3 | `0.0003` | `30.1s` | `121.0515` | `0.2228` | `3.45×` | `0` |
| `Ortho_Sphere_AdamW_lr2e4_dev3seeds` | `1` | 3 | `0.0002` | `22.2s` | `141.7190` | `0.2608` | `4.69×` | `0` |
| `EmpSOAP_Fixed_teig50_dev3seeds` | `50` | 3 | `0.0001` | `104.0s` | `137.2323` | `0.2525` | `1.00×` | `1` |
| `EmpSOAP_Fixed_teig20_s101` | `20` | 1 | `0.0001` | `196.6s` | `140.8900` | `0.2593` | `0.53×` | `1` |

- **Key Finding 1 (Muon Interior LR Discovery)**: Full 5-LR sweep on RTX 4090 D (`1e-4=341.56`, `3e-4=122.58`, `1e-3=139.95`, `3e-3=152.27`, `1e-2=157.88`) identified `lr=3e-4` as Muon's strict interior optimum (`121.0515 ± 1.1106`, `-18.9 nats` stronger than Stage-0c's `lr=1e-3`). Even against this upgraded steelman, **`Exact-KFS-Cholesky` (`102.3233`) wins by `-18.73 nats` (`-0.0345 bpd`, `>16σ`)**.
- **Key Finding 2 (Zero-`eigh` Strict Pareto Dominance)**: Stretching `EmpSOAP_Fixed` to `t_eig=50` still costs `104.0s/seed` (`2.3×` slower than `Exact-KFS t_chol=1`, `2.5×` slower than `t_chol=10`) while reaching only `137.2323` (`+34.9 nats` worse) with `1/3` NaN; `t_eig=20` costs `196.6s` (`4.3×` slower) and hits NaN at epoch 10 (`140.8900`); `t_eig=5` exceeded `900s` (`>17×` slower). Every `Exact-KFS-Cholesky` cadence (`t_chol ∈ {1, 5, 10}`) achieves `0` NaNs and strictly dominates `EmpSOAP_Fixed` in both speed and accuracy.

## 2. B2: Strictly Disjoint G5 Holdout Replication (`seeds = [201, 202, 203, 204, 205]`)
Source: `results/tier2_confirm_summary.json`, `results/fig_data/fig1_holdout_core_moat_summary.csv`. Overall holdout suite win rate vs strongest steelman baseline: **`8/8`**.

| Holdout Suite | Domain | `Exact-KFS-Cholesky` (Mean ± 95% CI) | Strongest Baseline (`arm`) | Strongest Baseline (Mean ± 95% CI) | Paired Δ (`KFS − Base` ± 95% CI) | Paired `t`-stat | Seed Wins |
|---|---|---:|---|---:|---:|---:|---:|
| `binarized_mnist_k64` | `high_d_spatial_image` | **`102.3416 ± 0.3626`** (`n=5`) | `Uniform_Sphere_Muon_lr3e4` | `120.6032 ± 0.4154` (`n=5`) | **`-18.2616 ± 0.4056`** | `-125.01` | **`5/5`** |
| `binarized_fashion_mnist_k64` | `high_d_spatial_image` | **`139.7825 ± 0.2682`** (`n=5`) | `Uniform_Sphere_Muon_lr3e4` | `156.8416 ± 0.9909` (`n=5`) | **`-17.0591 ± 0.9918`** | `-47.76` | **`5/5`** |
| `digits_dequant_d64` | `continuous_l2_rbf` | **`49.0042 ± 0.0931`** (`n=5`) | `Uniform_Sphere_EmpSOAP_Fixed` | `50.6690 ± 0.3917` (`n=5`) | **`-1.6648 ± 0.3927`** | `-11.77` | **`5/5`** |
| `mnist14_cont_d196` | `continuous_l2_rbf` | **`198.4189 ± 0.3261`** (`n=5`) | `Uniform_Sphere_EmpSOAP_Fixed_lr3e4` | `213.1142 ± 1.0619` (`n=4`) | **`-14.6744 ± 1.4958`** | `-31.22` | **`4/4`** |
| `plants_hclt_m1` | `deep_true_hclt_m1` | **`13.0429 ± 0.2614`** (`n=5`) | `Uniform_Sphere_Muon` | `13.5106 ± 0.1052` (`n=5`) | **`-0.4677 ± 0.2887`** | `-4.50` | **`5/5`** |
| `baudio_hclt_m1` | `deep_true_hclt_m1` | **`39.8978 ± 0.0292`** (`n=5`) | `PyJuice_Cat2_ParamMatched` | `40.7879 ± 0.0198` (`n=5`) | **`-0.8901 ± 0.0364`** | `-67.91` | **`5/5`** |
| `plants_sos_m4` | `non_monotone_sos_hclt` | **`12.7776 ± 0.0390`** (`n=5`) | `Uniform_Sphere_AdamW` | `13.4870 ± 0.0768` (`n=5`) | **`-0.7093 ± 0.0835`** | `-23.59` | **`5/5`** |
| `plants_sos_m16` | `non_monotone_sos_hclt` | **`12.7609 ± 0.0580`** (`n=5`) | `Uniform_Sphere_AdamW` | `13.4070 ± 0.2171` (`n=5`) | **`-0.6461 ± 0.1892`** | `-9.48` | **`5/5`** |

### Full Per-Suite Holdout Breakdown (All Arms)
#### `binarized_mnist_k64` — Binarized MNIST (D=784, K=64, 12ep)
| Arm | Seeds | Params | Test NLL (Mean ± 95% CI) | BPD | Wall-Clock (s/seed) | Paired Δ vs Exact-KFS | Seed Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Uniform_Exact_KFS_Cholesky` | 5 | `4,286,528` | `102.3416 ± 0.3626` | `0.1883` | `47.3s` | *(ours)* | — |
| `Ortho_Sphere_AdamW` | 5 | `4,286,528` | `141.6159 ± 1.7545` | `0.2606` | `23.7s` | `-39.2743` (`t=-53.43`) | `5/5` |
| `Uniform_Sphere_AdamW` | 5 | `4,286,528` | `153.6357 ± 2.5148` | `0.2827` | `23.5s` | `-51.2941` (`t=-56.23`) | `5/5` |
| `Uniform_Sphere_Muon` | 5 | `4,286,528` | `139.3842 ± 0.6613` | `0.2565` | `31.8s` | `-37.0426` (`t=-115.85`) | `5/5` |
| `Uniform_Diag_AGF_Adam` | 5 | `4,286,528` | `146.0315 ± 3.3321` | `0.2687` | `26.1s` | `-43.6899` (`t=-35.23`) | `5/5` |
| `Uniform_Sphere_Muon_lr3e4` | 5 | `4,286,528` | `120.6032 ± 0.4154` | `0.2219` | `30.7s` | `-18.2616` (`t=-125.01`) | `5/5` |

#### `binarized_fashion_mnist_k64` — Binarized FashionMNIST (D=784, K=64, 12ep)
| Arm | Seeds | Params | Test NLL (Mean ± 95% CI) | BPD | Wall-Clock (s/seed) | Paired Δ vs Exact-KFS | Seed Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Uniform_Exact_KFS_Cholesky` | 5 | `4,286,528` | `139.7825 ± 0.2682` | `0.2572` | `48.4s` | *(ours)* | — |
| `Ortho_Sphere_AdamW` | 5 | `4,286,528` | `189.3970 ± 0.5425` | `0.3485` | `23.8s` | `-49.6145` (`t=-240.07`) | `5/5` |
| `Uniform_Sphere_Muon` | 5 | `4,286,528` | `179.9797 ± 5.1656` | `0.3312` | `32.7s` | `-40.1973` (`t=-21.18`) | `5/5` |
| `Uniform_Diag_AGF_Adam` | 5 | `4,286,528` | `191.5750 ± 2.0570` | `0.3525` | `27.3s` | `-51.7925` (`t=-68.52`) | `5/5` |
| `Uniform_Sphere_Muon_lr3e4` | 5 | `4,286,528` | `156.8416 ± 0.9909` | `0.2886` | `31.6s` | `-17.0591` (`t=-47.76`) | `5/5` |

#### `digits_dequant_d64` — Digits Dequantized L2-RBF (D=64, K=32, 30ep)
| Arm | Seeds | Params | Test NLL (Mean ± 95% CI) | BPD | Wall-Clock (s/seed) | Paired Δ vs Exact-KFS | Seed Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Uniform_Exact_KFS_Cholesky` | 5 | `89,120` | `49.0042 ± 0.0931` | — | `26.0s` | *(ours)* | — |
| `Uniform_Sphere_EmpSOAP_Fixed` | 5 | `89,120` | `50.6690 ± 0.3917` | — | `20.3s` | `-1.6648` (`t=-11.77`) | `5/5` |
| `Uniform_Sphere_Muon` | 5 | `89,120` | `51.4259 ± 0.4038` | — | `22.0s` | `-2.4216` (`t=-18.42`) | `5/5` |
| `Uniform_Sphere_AdamW` | 5 | `89,120` | `55.9056 ± 1.9835` | — | `18.7s` | `-6.9014` (`t=-9.46`) | `5/5` |
| `Uniform_Diag_AGF_Adam` | 5 | `89,120` | `69.2524 ± 0.2475` | — | `19.9s` | `-20.2482` (`t=-303.63`) | `5/5` |

#### `mnist14_cont_d196` — MNIST-14x14 Continuous L2-RBF (D=196, K=32, 20ep)
| Arm | Seeds | Params | Test NLL (Mean ± 95% CI) | BPD | Wall-Clock (s/seed) | Paired Δ vs Exact-KFS | Seed Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Uniform_Exact_KFS_Cholesky` | 5 | `274,976` | `198.4189 ± 0.3261` | — | `181.9s` | *(ours)* | — |
| `Uniform_Sphere_EmpSOAP_Fixed` | 5 | `274,976` | `222.6159 ± 1.5510` | — | `144.8s` | `-24.1970` (`t=-36.93`) | `5/5` |
| `Uniform_Sphere_Muon` | 4 | `274,976` | `229.8591 ± 0.7413` | — | `156.4s` | `-31.4194` (`t=-108.69`) | `4/4` |
| `Uniform_Sphere_EmpSOAP_Fixed_lr3e4` | 4 | `274,976` | `213.1142 ± 1.0619` | — | `140.8s` | `-14.6744` (`t=-31.22`) | `4/4` |

#### `plants_hclt_m1` — UCI Plants True HCLT (D=69, H=15, K=32, M=1, 35ep)
| Arm | Seeds | Params | Test NLL (Mean ± 95% CI) | BPD | Wall-Clock (s/seed) | Paired Δ vs Exact-KFS | Seed Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Uniform_Exact_KFS_Cholesky` | 5 | `74,080` | `13.0429 ± 0.2614` | — | `58.0s` | *(ours)* | — |
| `Uniform_Sphere_Muon` | 5 | `74,080` | `13.5106 ± 0.1052` | — | `48.1s` | `-0.4677` (`t=-4.50`) | `5/5` |
| `Uniform_Sphere_EmpSOAP_Fixed` | 5 | `74,080` | `13.5942 ± 0.0576` | — | `44.8s` | `-0.5513` (`t=-6.07`) | `5/5` |
| `Uniform_Sphere_AdamW` | 5 | `74,080` | `14.1064 ± 0.1012` | — | `42.0s` | `-1.0635` (`t=-9.64`) | `5/5` |
| `PyJuice_Cat2_ParamMatched` | 5 | `90,514` | `13.8599 ± 0.0187` | — | `5.4s` | `-0.8170` (`t=-8.93`) | `5/5` |
| `Cirkit_031_SquaredHCLT_AdamW` | 5 | `123,232` | `14.2739 ± 0.2253` | — | `51.1s` | `-1.2309` (`t=-7.60`) | `5/5` |

#### `baudio_hclt_m1` — UCI Baudio True HCLT (D=100, H=22, K=32, M=1, 35ep)
| Arm | Seeds | Params | Test NLL (Mean ± 95% CI) | BPD | Wall-Clock (s/seed) | Paired Δ vs Exact-KFS | Seed Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Uniform_Exact_KFS_Cholesky` | 5 | `107,808` | `39.8978 ± 0.0292` | — | `89.3s` | *(ours)* | — |
| `Uniform_Sphere_Muon` | 5 | `107,808` | `41.5228 ± 0.6145` | — | `73.6s` | `-1.6250` (`t=-7.34`) | `5/5` |
| `Uniform_Sphere_EmpSOAP_Fixed` | 5 | `107,808` | `42.3510 ± 0.2919` | — | `71.7s` | `-2.4532` (`t=-22.05`) | `5/5` |
| `Uniform_Sphere_AdamW` | 4 | `107,808` | `42.3591 ± 0.6311` | — | `65.4s` | `-2.4531` (`t=-12.38`) | `4/4` |
| `PyJuice_Cat2_ParamMatched` | 5 | `123,084` | `40.7879 ± 0.0198` | — | `5.1s` | `-0.8901` (`t=-67.91`) | `5/5` |

#### `plants_sos_m4` — UCI Plants Non-Monotone SoS-HCLT (D=69, K=32, M=4, 35ep)
| Arm | Seeds | Params | Test NLL (Mean ± 95% CI) | BPD | Wall-Clock (s/seed) | Paired Δ vs Exact-KFS | Seed Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Uniform_Exact_KFS_Cholesky` | 5 | `74,176` | `12.7776 ± 0.0390` | — | `60.9s` | *(ours)* | — |
| `Uniform_Sphere_AdamW` | 5 | `74,176` | `13.4870 ± 0.0768` | — | `43.9s` | `-0.7093` (`t=-23.59`) | `5/5` |
| `Uniform_Diag_AGF_Adam` | 5 | `74,176` | `14.2012 ± 0.0690` | — | `46.4s` | `-1.4236` (`t=-51.90`) | `5/5` |

#### `plants_sos_m16` — UCI Plants Non-Monotone SoS-HCLT (D=69, K=32, M=16, 35ep)
| Arm | Seeds | Params | Test NLL (Mean ± 95% CI) | BPD | Wall-Clock (s/seed) | Paired Δ vs Exact-KFS | Seed Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Uniform_Exact_KFS_Cholesky` | 5 | `74,560` | `12.7609 ± 0.0580` | — | `61.6s` | *(ours)* | — |
| `Uniform_Sphere_AdamW` | 5 | `74,560` | `13.4070 ± 0.2171` | — | `43.4s` | `-0.6461` (`t=-9.48`) | `5/5` |
| `Uniform_Diag_AGF_Adam` | 5 | `74,560` | `14.2010 ± 0.0749` | — | `46.3s` | `-1.4400` (`t=-32.17`) | `5/5` |

## 3. B2 Boundary Closures & Honest Non-Winning Regimes
Source: `results/tier2_b1_and_b2_boundaries.json`, `results/fig_data/fig5_accidents_damping_and_lr_interior_audit.csv`.

1. **`digits_dequant_d64` Muon Upper-Edge Closure**: Stage-0c R3 found `lr=3e-3 = 51.4491`; Tier-2 tested `lr=1e-2 = 59.9406` (3 seeds) and `lr=3e-2 = 68.5404` (s101), rigorously proving `lr=3e-3` is the strict interior optimum.
2. **`mnist14_cont_d196` 30-Epoch De-Truncation (Cleared for Main Table)**: Full 30-epoch interior sweep found `Uniform_Sphere_AdamW` strict interior `lr=2e-4 = 222.9698 ± 0.4505` (`1e-4=223.35, 5e-4=226.69`) and `Uniform_Sphere_EmpSOAP_Fixed` `lr=3e-4 = 212.3763 ± 0.3766` (`1e-3=225.02`). `Exact-KFS` (`198.5084`) beats both by **`-24.46`** and **`-13.87 nats`**, further confirmed on 5 disjoint holdout seeds `[201..205]`.
3. **`accidents (D=111, H=16)` Mechanistic Damping / Trust-Region Interventions (Honest Failure Boundary)**:

| Intervention | Damping | `kl_clip` | `t_chol` | Train NLL | Valid NLL | Test NLL | Gen Gap | Median `κ(A)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `KFS_d1e-2_kl0p05_t5` | `0.01` | `0.05` | `5` | `27.0365` | `27.0087` | `27.2996` | `-0.0279` | `6.92e+06` |
| `KFS_d3e-2_kl0p02_t5` | `0.03` | `0.02` | `5` | `27.2899` | `27.2374` | `27.5467` | `-0.0525` | `4.56e+06` |
| `KFS_d1e-1_kl0p10_t5` | `0.1` | `0.1` | `5` | `27.2295` | `27.1910` | `27.4836` | `-0.0385` | `8.27e+06` |
| `KFS_d1e-2_kl0p15_t1` | `0.01` | `0.15` | `1` | `27.3384` | `27.2615` | `27.5471` | `-0.0768` | `8.41e+08` |

   Moderate damping (`KFS_d1e-2_kl0.05_t5`) improves test NLL from Stage-0b default `27.4283` to **`27.2996`** (lowering median `κ(A)` from `8.71e6` to `6.92e6`), whereas over-damping (`d=3e-2/1e-1`) degrades to `27.55/27.48` and loosening `kl_clip=0.15, t_chol=1` explodes `κ(A)` to `8.41e8` (`27.55`). Even with optimal damping, `Exact-KFS` still trails Param-Matched `PyJuice` (`27.0597`) and `Uniform_Sphere_AdamW` (`27.0805`) by `~0.22–0.24 nats`, cleanly bounding the sparse near-deterministic binary-feature underfitting regime.
4. **Other Explicitly Bounded Non-Winning Regimes**: `dna (D=180, H=54)` where `EmpSOAP_Fixed` (`79.6563`) edges `Exact-KFS` (`79.7345`) by `-0.078 nats`; `Tucker/TTN (plants K=16)` where 1-site canonical DMRG (`13.4556`) beats `Exact-KFS-Tucker` (`13.6721`) by `-0.22 nats`; and `PyJuice` Triton EM's `7×–15×` pure post-JIT speed advantage on monotone binary HCLTs.

## 4. Publication-Ready Figure Data Inventory (`results/fig_data/`)
1. `results/fig_data/fig1_holdout_core_moat_summary.csv` — Complete disjoint G5 holdout `[201..205]` summary table with 95% CIs, paired deltas, paired `t`-statistics, and seed win rates across all domains.
2. `results/fig_data/fig2_mnist_k64_speed_accuracy_pareto.csv` — Binarized MNIST `D=784, K=64` wall-clock vs NLL/BPD Pareto frontier (`Exact-KFS t_chol ∈ {1,5,10}` vs `EmpSOAP t_eig ∈ {20,50}` vs `Muon` vs `Ortho_AdamW`).
3. `results/fig_data/fig3_learning_curves_wallclock_mnist_fashion.csv` — Epoch-by-epoch wall-clock learning curves (mean ± std across 5 holdout seeds) for Binarized MNIST and Binarized FashionMNIST.
4. `results/fig_data/fig4_sos_scaling_and_pyjuice_param_matched.csv` — Non-monotone SoS-PC scaling (`M ∈ {1, 4, 16}` 5-seed holdout) + A3a 6-UCI strict parameter-matched `PyJuice` parity table.
5. `results/fig_data/fig5_accidents_damping_and_lr_interior_audit.csv` — `accidents` 4 mechanistic interventions (`κ(A)` + train/valid/test NLL) and all B1/B2 interior LR sweeps.

## 5. Tier-2 Compute Ledger & Reproducibility / Immutability Audit
| Job | GPU (RTX 4090 D) | Script | Raw JSON Output | Wall Seconds | GPU-Hours |
|---|---|---|---|---:|---:|
| T1 (B1 & B2 Boundaries) | `beijin8n1-gpu0` | `tier2_b1_and_b2_boundaries.py` | `results/tier2_b1_and_b2_boundaries.json` | `3600.5s` | `1.0001` |
| T2 (Holdout UCI & SoS) | `beijin8n1-gpu5` | `tier2_b2_holdout_uci_sos.py` | `results/tier2_b2_holdout_uci_sos.json` | `4600.5s` | `1.2779` |
| T3 (Holdout Images & Cont.) | `beijin8n1-gpu7` | `tier2_b2_holdout_image_cont.py` | `results/tier2_b2_holdout_image_cont.json` | `4600.5s` | `1.2779` |
| T4 (Holdout Steelman Polish) | `beijin8n1-gpu5` | `tier2_t4_holdout_steelman_polish.py` | `results/tier2_t4_holdout_steelman_polish.json` | `1140.5s` | `0.3168` |
| **Total Tier-2 Confirm** | **RTX 4090 D (FP32)** | — | `results/tier2_confirm_summary.json` | **`13942.0s`** | **`3.8728 / 4.0000`** |

- **Immutability**: All 19 Stage-0 historical JSONs, `scope.json`, and `novelty_audit_log.json` are 0-byte untouched relative to Gate 1 Round 3 anchor `5ca5fda94838f7abb2ff0791f0fb32d2ebdc895a`.
- **Remote Checkpoints**: `0` weight/checkpoint files retained on remote GPUs (all metrics logged cleanly to JSON).
