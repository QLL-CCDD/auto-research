# AR105-05 Stage-0a Probe Report — Recommendation: **STOP** (Do Not Enter Stage-0b)

- **Idea ID**: `AR105-05` (`Euclid-ANOVA-BN` & TTA Uniform-Marginal Shortcut)
- **Branch**: `remote-exp/AR105-05`
- **Hardware & Precision**: Single `NVIDIA GeForce RTX 4090 D` (`beijin-4090D-8-node-01`, `beijin8n1-gpu1` via `a2r` per-GPU queue), strict `torch.float32` (`allow_tf32=False`, `cudnn.allow_tf32=False`, G12 same-GPU all-arm parity).
- **Stage-0a Runtime**: `3286.3s` (`0.9129 GPUh` total for both datasets × 6 domains × 4 streams × 2 strictly disjoint stratified folds × 29 arms; CIFAR-10 `0.28 GPUh`, CIFAR-100 `0.63 GPUh`).
- **Raw Data & Reproducible Code**:
  - `experiments/remote_20261225_AR105_05_tta_marginal_shortcut_anovabn/results/stage0a_results.json`
  - `experiments/remote_20261225_AR105_05_tta_marginal_shortcut_anovabn/{run_stage0a.py,run_stage0a.sh,methods.py,models_cifar.py,streams.py}`

## 1. Cold-Water Four Questions (Stage-0a)

- **Q1 ($\Delta_{\text{net}}$ vs strongest baselines)**:
  - **CIFAR-10-C (`WideResNet-28-10`, 5-corr mean, $N=2000\times 2$ disjoint folds, $B=100$)**:
    - `euclid_anova_bn` (`IID 79.9 / DIR 76.6 / PART30 78.3 / 1CLS 66.5 | WRST 66.5 | S1P 78.6`) beats `RoTTA` (`PART30 57.4`, `+20.9 pp`), `NOTE` (`PART30 66.1`, `+12.2 pp`), `BN-Adapt` (`1CLS 22.3`, `+44.2 pp`), `NEO` (`1CLS 27.3`, `+39.2 pp`), `IABN` (`WRST 62.1`, `+4.4 pp`), and `SourceMean+BatchVar` (`WRST 35.5`, `+31.0 pp`), **but** loses `-7.8 pp` on `1-Class / Worst-Stream` to 3-line `spatial_in_source_bn` (`74.3%` vs `66.5%`, though `spatial_in_source_bn` drops `-8.1 pp` on Clean IID), loses `-3.1 pp` to `hard_orthobn` (`69.6%`), loses `-2.2 pp` to `TEMA` on `Dir(0.1)` (`78.8%` vs `76.6%`), and fails the G27 Clean `1-Class` retention threshold (`-9.5 pp` drop vs `<= 6.0 pp` limit).
  - **CIFAR-100-C (`ResNeXt-29`, 5-corr mean, $N=5000\times 2$ full disjoint folds, $B=50$)**:
    - `euclid_anova_bn` (`IID 62.4 / DIR 60.9 / PART30 60.9 / 1CLS 29.2 | WRST 29.2 | S1P 65.8`) **catastrophically fails** against multiple existing baselines:
      - `UnMix-TNS` (`2401.08328`): `WRST 56.8` (**`+27.6 pp` above Ours**), `1CLS 58.7` (**`+29.5 pp` above Ours**), `DIR 62.1` (`+1.2 pp`), `IID 63.4` (`+1.0 pp`), Clean 1-Class `-5.6 pp` (passes G27 vs Ours **`-36.5 pp`**).
      - `TEMA` (`2312.09486`): `IID 66.4 / DIR 63.5 / PART30 61.6 / 1CLS 52.5 | WRST 52.5 | S1P 66.8` — **dominates `euclid_anova_bn` on all 6 columns simultaneously** (`+4.0 / +2.6 / +0.7 / +23.3 / +23.3 / +1.0 pp`).
      - 2-line stateless `EMA-BN(0.2)` (`2110.04065`): `IID 66.8 / DIR 64.5 / PART30 64.6 / 1CLS 28.0` — beats `euclid_anova_bn` on IID (`+4.4 pp`), Dir (`+3.6 pp`), Partial-30% (`+3.7 pp`), and Step-1 (`+1.0 pp`).
      - Frozen `Source` (`WRST 50.7`, `1CLS 52.5`) and memory-free `IABN` (`WRST 51.1`, `1CLS 53.0`) both beat `euclid_anova_bn` by **`> +21 pp`** on `1-Class` and `Worst-Stream`.
- **Q2 (Diagnostic vs Method separation)**:
  - **Diagnostic (Uniform-Marginal Shortcut) partially confirmed**: on CIFAR-10-C, 0-grad `Sinkhorn` captures `35.5%` (`+8.74 / +24.59 pp`), `LogitCenter` `33.9%`, `NEO` `33.6%` of BN-Adapt IID gain before collapsing `-40.5` to `-54.8 pp` on 1-Class; on CIFAR-100-C, `LogitCenter` (`35.6%`) and `NEO` (`35.6%`) capture `35.6%` before collapsing `-43.3 pp` on 1-Class. Gradient decoupling (`Tent-FrozenBN`, `SAR-FrozenBN`) drops below `Source` on IID on both datasets (`52.0/58.7` vs `59.6` on C10; `5.9/42.8` vs `52.5` on C100), confirming standard Tent/SAR IID gains come primarily from the BN-Adapt step.
  - **Method (`Euclid-ANOVA-BN`) FALSIFIED at Stage-0a**: fails pre-registered G27 Clean 1-Class gate on both datasets (`-9.5 pp` on C10, **`-36.5 pp`** on C100) and loses decisively on C100 to `TEMA`, `UnMix-TNS`, `EMA-BN`, `IABN`, and `Source`.
- **Q3 (Where It Fails — Exact Mathematical Root Cause)**:
  - All pre-GPU algebraic invariants passed cleanly (C10: `max_orth_err=5.40e-14`, `max_decomp_err=5.73e-08`, `spatial_var_frac=0.885`, `homosced_CV=0.110`, `clean_s_perp=1.0018`; C100: `max_orth_err=6.74e-14`, `max_decomp_err=1.95e-07`, `spatial_var_frac=0.868`, `homosced_CV=0.132`, `clean_s_perp=1.0042`).
  - However, on high-class-count deep CNNs ($C=100$), between-class variance spreads across $C-1=99$ directions such that per-direction GAP $\eta_j$ is small (`eta_img_mean = 0.020`, `w_m_mean = 0.965` on `bn_1`). Thus soft weighting $w_m = (1-\eta_j)^2$ still adapts along almost all 99 between-class directions, wiping out single-class signal (`-36.5 pp` on zero-shift clean 1-Class). Conversely, hard projection (`Hard-OrthoBN`) removes too many variance directions and degrades Clean IID by `-9.7 pp` (`69.2%` vs `78.9%`). Per-mode anisotropic scaling (`euclid_anova_aniso`) improves IID (`+3.5` to `+3.9 pp`) but worsens Clean 1-Class collapse (`-15.0 pp` on C10, `-42.8 pp` on C100).
- **Q4 (Independent Sample Size)**:
  - CIFAR-10-C: 2 strictly disjoint class-stratified folds × 2,000 images = 4,000 unique images per domain × 6 domains (`24,000` unique evaluations per stream; SE `~0.35 pp` on 5-corruption mean).
  - CIFAR-100-C: 2 strictly disjoint class-stratified folds × 5,000 images = all 10,000 unique test images per domain × 6 domains (`60,000` unique evaluations per stream; SE `~0.22 pp`).

## 2. Hard-Stop Gate Checklist

| Gate | Threshold | CIFAR-10-C | CIFAR-100-C | Status |
|---|---|---|---|---|
| G27 Clean IID retention | drop `<= 1.0 pp` | `-0.1 pp` (`94.5` vs `94.6`) | `-0.2 pp` (`78.7` vs `78.9`) | PASS |
| G27 Clean 1-Class retention | drop `<= 6.0 pp` | **`-9.5 pp`** (`85.1` vs `94.6`) | **`-36.5 pp`** (`42.4` vs `78.9`) | **FAIL (STOP)** |
| Shortcut fraction (0-grad / BN-Adapt) | `>= 35%` & collapse `>= 15 pp` | `35.5%` (`Sinkhorn`), `-54.8 pp` | `35.6%` (`NEO/LogitC`), `-43.3 pp` | PASS (marginal) |
| Beat BN-Adapt/NEO/CSN on Dir(0.1) & 1-Cls | `>= +8.0 pp` | vs CSN Dir `+4.5 pp` (FAIL) | vs CSN Dir `+1.0 pp` (FAIL) | **FAIL (STOP)** |
| Beat RoTTA/NOTE/TEMA on Part30 & Step-1 | `>= +4.0 pp` | PASS (`+13.0` to `+20.9 pp`) | vs TEMA `-0.7 / -1.0 pp` (**FAIL**) | **FAIL (STOP)** |
| Beat memory-free steelmen (`IABN`, `UnMix-TNS`, `EMA-BN`, `Spatial-IN`) on Worst-Stream | positive net gain | `-7.8 pp` vs `Spatial-IN` (`66.5` vs `74.3`) | **`-27.6 pp`** vs `UnMix-TNS`, **`-23.3 pp`** vs `TEMA`, **`-21.9 pp`** vs `IABN/Source` | **FAIL (STOP)** |

## 3. Proposal to Coordinator

- **Primary Recommendation**: **STOP `AR105-05`** at Stage-0a without spending Stage-0b (`2.2 GPUh`) on ImageNet-C. The core `Euclid-ANOVA-BN` soft-weighting mechanism is cleanly falsified at $C=100$ (high-$C$ per-direction $\eta_j$ dilution creates an inescapable dilemma between 1-Class collapse under soft weights and Clean IID collapse under hard projection), and existing baselines (`UnMix-TNS`, `TEMA`, `EMA-BN`) already dominate it on `CIFAR-100-C`.
- **Optional Salvage Lead (for coordinator's backlog, NOT executed here)**: The diagnostic finding (Uniform-Marginal Shortcut + BN-vs-Gradient decoupling showing `Tent/SAR` Frozen-BN falls below `Source` on IID, and `RoTTA`/`NOTE` collapsing on persistent `Partial-Class 30%`) is real, and `UnMix-TNS` vs `TEMA` vs `Spatial-IN` reveals an interesting trade-off across `Clean / Partial-30% / 1-Class`—if desired as a separate pure-diagnostic lead, it should be evaluated independently without `Euclid-ANOVA-BN`.
