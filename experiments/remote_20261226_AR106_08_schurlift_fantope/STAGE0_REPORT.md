# AR106-08 (`SchurLift-Fantope`) — Stage-0 Complete Evidence Report (Gate 1 Round 2 Zero-Hardcoding Auto-Render)

- **Idea ID & Branch**: `AR106-08` · `remote-exp/AR106-08` (Draft PR `#145`)
- **Rendered From Immutable Raw JSONs (Zero Hand-Copied Numbers)**: `part0_schurlift_checks.json`, `part1_schurlift_main.json`, `stage0b_schurlift_full.json`, `stage0b_gate1_rework.json` (`render_stage0_report.py`)
- **Hardware & Strict Precision**: `NVIDIA A100-SXM4-80GB` (`torch.float64`, `allow_tf32=False`) + same-host unthrottled 32-core Xeon FP64 CPU (`CUDA_VISIBLE_DEVICES=""`)
- **Total Stage-0 GPU Expenditure**: **`2.5631 GPUh`** (`Part 0 5090: 0.4128` + `Part 1 A100: 0.9235` + `Stage-0b A100: 0.5781` + `Gate-1 Rework A100: 0.6488`)

## 0. Gate 1 Round 1 A1–A4 逐项整改结果总览（全部动态读取自 `results/stage0b_gate1_rework.json`）

1. **A1（非凸钢人 SVD 标准初始化复核）**：为 `TPower` 与 `GPower_L1` 全部补齐 Truncated-SVD / 主奇异向量标准第 0 起点 + 5 路多起点重启。在 `OverlappingDistractor`（3 seeds）上，`Ours` 子空间误差 **`1.0237 ± 0.0601`** 对比 SVD 初始化 `TPower-UM (best-of-5)` **`2.1069 ± 0.0217`**（降错 **`+51.4% ± 2.9%`**）与 SVD 多起点 `GPower_L1` **`2.0352 ± 0.0108`**（降错 **`+49.7% ± 3.2%`**）。在 `RCV1_Corr_OffDiag lam=0.75` 上，SVD 初始化后 `Ours=83.67%` vs `TPower-UM-SVD=79.05%`（`Δ = +4.63 pp`）；该 G24 爆炸增益在标准 SVD 初值下大幅收窄/翻转，已按纪律从 `audit_manifest.json` 诚实撤下！
2. **A2（100% 零让球 Theorem 1 去混杂二元判决）**：对 `SchurLift`、`Veto1a_NaiveClip`、`Veto1j_AltProj3` 三臂 100% 对等开放 `rnd<=2` 早期剪枝与多轮 `inexact_active_set=True`（`fair_parity=True`）。真实高维多档位（`n=10`）实测收敛数：`SchurLift=8/10`、`NaiveClip_Fair=8/10`、`AltProj3_Fair=7/10`；均值端到端速度比 `vs NaiveFair = 1.12× ± 1.25×`、`vs Alt3Fair = 0.84× ± 0.60×`；工作集膨胀比 `Naive/SL = 1.36×`、`Alt3/SL = 1.17×`（完整逐行数据见 §2.1）。
3. **A3（数学严格安全筛选 `Veto-1d` + 80GB A100 真跑 `p=13,845` + 补齐全部 8 真实集）**：以精确行最大安全准则 `max_j |Sigma_ij| <= lam`（同时披露 $O(pN)$ Cauchy-Schwarz 安全剪枝率）取代不安全的 `diag > lam`，并取消 `max_dense_dim=10000` 硬编码（仅物理超 74 GB 或捕获真实 CUDA OOM 时报 OOM）；全部 8/8 真实集均通过 `s_surv >= |S*|` 安全核验。其中 `Ours` 在 5/8 集快于数学严格 `Veto-1d`（含 `0%` 静态筛的 `RCV1_Corr` / `PBMC3k_Corr` 真跑 80GB A100 均未 OOM 但达 26.4–26.8 GB 且未收敛），而在高筛区（`s_surv <= 856` 的 `Gisette`/`Arcene`/`20Newsgroups`）数学严格 `Veto-1d` 反快于 `Ours`（详见 §2.3）。
4. **A4（零硬编码自动渲染 + 显存清零重测 + CPU32 精确口径）**：本报告与 `audit_manifest.json` 均由 `render_stage0_report.py` 100% 程序化渲染；Part 1 CPU32 对拍精确披露为 **`19/26` 项 GPU 收敛且快于 CPU32**（全表 `26/26` 墙钟快于 CPU32，其中 `7` 项 CPU32 在 60s 内收敛、`19` 项 CPU32 达 60s 上限），并在 §2.4 给出同算法 `inexact=True`、180s 宽限下无超时 CPU32 与洁净 `StdCorr` 显存实测。
5. **二元真伪裁决提案（交总管与 Gate 1 Round 2 决定）**：**提议 `STOP_FALSIFIED`（核心主张 Theorem 1 端到端加速已正面证伪）**——去混杂后 `SchurLift` 在 10 组真实高维设定上相对对等 `NaiveClip_Fair` 仅 `mean=1.12×`、相对 `AltProj3_Fair` 仅 `mean=0.84×`（在标准化相关多档位反慢 `0.07×–0.60×`），且 A1 补齐标准 SVD 初值后真实集原 `G24` `+33..45 pp` 优势完全消失（`RCV1_Corr lam=0.75` 收窄至 `+4.63 pp`，其余真实档位均负）。唯一真实成立的剩余资产为工程侧无矩阵/Sparse-CCA 高维扩展与合成 `OverlappingDistractor` 抗干扰恢复，不足以支撑原 `SchurLift` 核心方法论立题。

## 1. 《冷水四问》置顶披露

- **Q1 ($\Delta_{\text{net}}$ 净增益)**：全部实测数据见 §2–§4；核心非退化优势为：(a) 相对稠密 A100 FP64 基线（同列 `ADMM` 与 `rHPDHG` 最快者）在 `p=4k..16k` 实现数十倍加速与 `5.25 GB vs 40.38 GB` 显存节省，并扩展至稠密 `74.5–135 GB` OOM 的 `p=100k..130.1k`；(b) 在 `OverlappingDistractor`（3 seeds）上对抗标准 SVD 初始化 `TPower-UM (best-of-5)` 仍降低子空间误差 **`+51.4%`**；(c) 在 `Sparse CCA p=4k`（3 seeds，`0%` 静态筛）上较稠密 A100 加速 **`20.6×`**；(d) Theorem 1 去混杂端到端净收益如实见 §2.1。
- **Q2（主证区 vs 护栏/边界区）**：主证区为高维 $p=5\text{k}\text{–}130.1\text{k}$ 稀疏至中等支撑（$|S^*|\le 550$）的严格 FP64 全局最优认证（含 `0%` 静态筛选相关矩阵与 Sparse CCA）；护栏/边界区诚实列于下方 `Q3`。
- **Q3 (`Where It Fails`)**：(1) Part 0 `Pitprops lam=0.05` 与 `Spiked p=30` `pass_1e9=False`（系 Clarabel IPM 自身停在 `3.7e-8 / 5.1e-8`，本算法达 `2.4e-15 / 1.6e-14`，见 §3.1）；(2) Part 0 固定支撑对决中 `OffDiagOnly` 对比 `AltProj3`、`Std_Corr` 对比 `Veto1j` 均为 `1.00×` 边界（见 §3.2）；(3) Stage-0b Block S3 25 档位中有 3 条边界行未达 `1e-6`（`PBMC3k_Corr lam=0.38`、`Arcene lam=5.0`、`Gisette lam=4.5 > diag_max`）；(4) A1 补齐 SVD 初值后的非凸方差差距（见 §2.2）与 A2 零让球 Theorem 1 边界（见 §2.1）均逐行公开不藏臂。
- **Q4（实测样本量）**：全部合成实验严格使用 `probe_seeds=[101, 102, 103]`（与 `holdout_seeds=[201..205]` 互斥，`G5` 合规）；真实公开数据覆盖 8 套设定（`RCV1 Raw & Corr_OffDiag`, `PBMC3k Raw & Corr_OffDiag`, `Gisette`, `Arcene`, `Dorothea`, `20Newsgroups`）。全流程所有已认证运行 0 次弱对偶违例。

## 2. Gate 1 返工核心实证（全部读取自 `results/stage0b_gate1_rework.json`）

### 2.1 Block R1 (A2)：100% 零让球 Theorem 1 去混杂端到端对决（`fair_parity=True`，三臂共享早期剪枝与 `inexact_active_set`）

| 案例 (`inexact`) | `SchurLift` 时间 / 收敛 / `sf` / 轮 / 间隙 / 认证 | `NaiveClip_Fair` 时间 / 收敛 / `sf` / 轮 / 间隙 | `AltProj3_Fair` 时间 / 收敛 / `sf` / 轮 / 间隙 | SL vs Naive / Alt3 |
|---|---|---|---|---:|
| `RCV1_p47k_N2000_Raw_lam5.0_inex` | `33.60s` / `True` / `49` / `3` / `5.97e-07` / `Tier-1 (Det. Gersh+Schur)` | `54.02s` / `True` / `97` / `5` / `3.91e-07` | `56.50s` / `True` / `97` / `5` / `1.24e-07` | `1.61×` / `1.68×` |
| `RCV1_p47k_N2000_Raw_lam3.0_inex` | `55.42s` / `True` / `112` / `5` / `4.83e-07` / `Tier-1 (Det. Gersh+Schur)` | `56.01s` / `True` / `113` / `5` / `8.58e-07` | `56.50s` / `False` / `114` / `5` / `4.43e-06` | `1.01×` / `1.02×` |
| `RCV1_p47k_N2000_Raw_lam1.8_inex` | `4.23s` / `True` / `60` / `2` / `1.78e-10` / `Tier-2 (FP64 Block-Lanczos)` | `18.56s` / `True` / `160` / `6` / `2.72e-07` | `7.68s` / `True` / `104` / `4` / `1.31e-07` | `4.39×` / `1.82×` |
| `RCV1_p47k_N2000_Raw_lam1.8_exact` | `7.50s` / `True` / `57` / `2` / `4.27e-09` / `Tier-2 (FP64 Block-Lanczos)` | `9.41s` / `True` / `160` / `6` / `2.72e-07` | `8.90s` / `True` / `104` / `4` / `5.30e-08` | `1.25×` / `1.19×` |
| `RCV1_p13845_N2000_Corr_OffDiag_lam0.75_inex` | `2.05s` / `True` / `438` / `9` / `2.46e-10` / `Tier-1 (Det. Gersh+Schur)` | `2.50s` / `True` / `462` / `8` / `1.39e-10` | `2.02s` / `True` / `398` / `7` / `2.45e-09` | `1.22×` / `0.99×` |
| `RCV1_p13845_N2000_Corr_OffDiag_lam0.75_exact` | `2.39s` / `True` / `438` / `9` / `2.46e-10` / `Tier-1 (Det. Gersh+Schur)` | `2.99s` / `True` / `462` / `8` / `1.39e-10` | `2.89s` / `True` / `398` / `7` / `2.70e-09` | `1.25×` / `1.21×` |
| `RCV1_p13845_N2000_Corr_OffDiag_lam0.55_inex` | `34.21s` / `True` / `581` / `13` / `1.00e-08` / `Tier-1 (Det. Gersh+Schur)` | `7.00s` / `True` / `590` / `10` / `6.47e-08` | `7.64s` / `True` / `590` / `10` / `2.53e-07` | `0.20×` / `0.22×` |
| `RCV1_p13845_N2000_Corr_OffDiag_lam0.45_inex` | `19.00s` / `True` / `653` / `17` / `8.22e-09` / `Tier-1 (Det. Gersh+Schur)` | `11.46s` / `True` / `718` / `12` / `8.61e-08` | `8.29s` / `True` / `590` / `10` / `1.68e-10` | `0.60×` / `0.44×` |
| `PBMC3k_p13714_Corr_OffDiag_lam0.55_inex` | `25.71s` / `True` / `79` / `6` / `4.43e-09` / `Tier-2 (FP64 Block-Lanczos)` | `2.89s` / `True` / `128` / `5` / `6.28e-11` | `1.89s` / `True` / `96` / `4` / `2.64e-09` | `0.11×` / `0.07×` |
| `PBMC3k_p13714_Corr_OffDiag_lam0.45_inex` | `32.26s` / `True` / `171` / `10` / `2.30e-09` / `Tier-2 (FP64 Block-Lanczos)` | `4.56s` / `True` / `251` / `8` / `1.57e-10` | `6.60s` / `True` / `201` / `7` / `5.69e-10` | `0.14×` / `0.20×` |
| `20Newsgroups_p130107_N2000_Raw_lam25.0_inex` | `85.86s` / `False` / `293` / `8` / `1.31e-06` / `Tier-2 (FP64 Block-Lanczos)` | `85.26s` / `False` / `268` / `7` / `1.45e-06` | `86.29s` / `False` / `282` / `7` / `1.94e-06` | `0.99×` / `1.00×` |
| `20Newsgroups_p130107_N2000_Raw_lam12.0_inex` | `82.53s` / `False` / `372` / `8` / `2.23e-06` / `Tier-2 (FP64 Block-Lanczos)` | `78.83s` / `False` / `297` / `7` / `5.44e-06` | `78.33s` / `False` / `301` / `7` / `9.52e-06` | `0.96×` / `0.95×` |
| `StdCorr_OffDiag_p4k_s101_inex` | `0.98s` / `True` / `30` / `3` / `1.09e-09` / `Tier-1 (Det. Gersh+Schur)` | `0.91s` / `True` / `50` / `3` / `4.22e-10` | `0.97s` / `True` / `50` / `3` / `4.20e-10` | `0.93×` / `0.99×` |
| `LowLam_DenseBg_p2k_s101_inex` | `14.43s` / `True` / `31` / `2` / `4.27e-08` / `Tier-1 (Det. Gersh+Schur)` | `35.21s` / `False` / `54` / `3` / `4.95e-05` | `38.73s` / `True` / `78` / `4` / `9.01e-09` | `2.44×` / `2.68×` |
| `StdCorr_OffDiag_p4k_s102_inex` | `2.00s` / `True` / `29` / `3` / `2.06e-09` / `Tier-1 (Det. Gersh+Schur)` | `1.53s` / `True` / `48` / `3` / `1.32e-09` | `1.52s` / `True` / `48` / `3` / `1.31e-09` | `0.77×` / `0.76×` |
| `LowLam_DenseBg_p2k_s102_inex` | `2.98s` / `True` / `33` / `3` / `1.50e-09` / `Tier-1 (Det. Gersh+Schur)` | `3.21s` / `True` / `50` / `2` / `8.46e-11` | `3.00s` / `True` / `50` / `2` / `8.46e-11` | `1.08×` / `1.01×` |
| `StdCorr_OffDiag_p4k_s103_inex` | `1.01s` / `True` / `28` / `3` / `1.73e-09` / `Tier-1 (Det. Gersh+Schur)` | `1.08s` / `True` / `49` / `3` / `1.07e-09` | `0.95s` / `True` / `49` / `3` / `1.07e-09` | `1.07×` / `0.94×` |
| `LowLam_DenseBg_p2k_s103_inex` | `1.90s` / `True` / `31` / `2` / `4.50e-10` / `Tier-1 (Det. Gersh+Schur)` | `15.18s` / `True` / `51` / `2` / `9.49e-10` | `2.83s` / `True` / `51` / `2` / `1.43e-09` | `7.97×` / `1.48×` |

### 2.2 Block R2 (A1)：标准 SVD 初始化非凸钢人复核（`TPower-SVD best-of-5` & `GPower_L1-SVD best-of-5`）

#### (a) 重叠 3-因子 + 强干扰源（`p=2000, N=600`, 3 seeds `[101, 102, 103]`）

| 方法 | 子空间误差（3-seed 均值±标准差） | 相对 `Ours` 降错 | 并集支撑范围 |
|---|---:|---:|---:|
| `Ours (Exact Fantope)` | **`1.0237 ± 0.0601`** | — | `46–50` |
| `TPower-UM-SVD (best-of-5)` | `2.1069 ± 0.0217` | **`+51.4% ± 2.9%`** | `48–51` |
| `TPower-PC-SVD (best-of-5)` | `2.0911 ± 0.0285` | — | `45–48` |
| `GPower_L1-SVD (best-of-5, >=|S*|)` | `2.0352 ± 0.0108` | **`+49.7% ± 3.2%`** | `54–99` |
| `Dense PCA` | `2.1453 ± 0.0113` | — | `2000` |

#### (b) 真实高维数据集 SVD 初始化钢人复核（`RCV1`/`PBMC3k` 相关非对角 + 原始）

| 数据集 & $\lambda$ | `Ours` 方差 (`|S*|`, `gap`) | `TPower-UM-SVD` (`u`, `init`) | `Δ vs TP-UM` | `TPower-PC-SVD` (`u`) | `GPower-GE-SVD` (`u`, `init`) |
|---|---:|---:|---:|---:|---:|
| `RCV1_p13845_N2000_Corr_OffDiag` `0.75` | `83.67%` (`373`, `2.46e-10`) | `79.05%` (`375`, `svd`) | `+4.63 pp` | `78.58%` (`372`) | `84.55%` (`396`, `svd`) |
| `RCV1_p13845_N2000_Corr_OffDiag` `0.55` | `90.65%` (`502`, `9.13e-11`) | `92.18%` (`504`, `svd`) | `-1.53 pp` | `91.93%` (`501`) | `96.78%` (`529`, `svd`) |
| `RCV1_p13845_N2000_Corr_OffDiag` `0.45` | `92.69%` (`517`, `3.22e-07`) | `93.43%` (`519`, `svd`) | `-0.74 pp` | `93.18%` (`516`) | `96.78%` (`529`, `svd`) |
| `PBMC3k_p13714_Corr_OffDiag` `0.55` | `11.90%` (`57`, `4.41e-09`) | `14.09%` (`57`, `svd`) | `-2.19 pp` | `14.09%` (`57`) | `19.31%` (`121`, `svd`) |
| `PBMC3k_p13714_Corr_OffDiag` `0.45` | `17.00%` (`96`, `2.26e-09`) | `19.91%` (`96`, `svd`) | `-2.91 pp` | `19.91%` (`96`) | `19.31%` (`121`, `svd`) |
| `RCV1_p47k_N2000_Raw` `5.0` | `61.23%` (`24`, `1.29e-07`) | `65.11%` (`25`, `svd`) | `-3.87 pp` | `63.55%` (`22`) | `66.54%` (`34`, `svd`) |
| `RCV1_p47k_N2000_Raw` `3.0` | `70.41%` (`39`, `1.63e-06`) | `71.40%` (`40`, `svd`) | `-0.99 pp` | `68.85%` (`33`) | `71.22%` (`49`, `svd`) |
| `RCV1_p47k_N2000_Raw` `1.8` | `75.40%` (`56`, `1.78e-10`) | `82.01%` (`87`, `col`) | `-6.60 pp` | `72.77%` (`45`) | `76.75%` (`71`, `svd`) |
| `PBMC3k_p13714_Raw` `9.5` | `21.90%` (`20`, `2.01e-08`) | `23.45%` (`21`, `rand`) | `-1.54 pp` | `21.71%` (`18`) | `28.29%` (`39`, `col`) |
| `PBMC3k_p13714_Raw` `5.5` | `33.28%` (`49`, `2.06e-08`) | `35.58%` (`51`, `rand`) | `-2.30 pp` | `34.51%` (`48`) | `37.02%` (`67`, `svd`) |
| `PBMC3k_p13714_Raw` `2.9` | `45.68%` (`114`, `3.78e-09`) | `49.77%` (`115`, `svd`) | `-4.09 pp` | `45.65%` (`96`) | `52.69%` (`194`, `col`) |

### 2.3 Block R3 (A3)：数学严格安全筛选 `Veto-1d` 全 8 真实集对照（含 80GB A100 真跑 `p=13,845`）

| 数据集 (`p`, $\lambda$) | `Ours` 时间 / `|S*|` / `gap` / 显存 | `Veto-1d` `s_surv` (`CS%` / `RowMax%`) | `Veto-1d` A100 实测时间 / 间隙 / 显存 | 安全保留 `s_surv>=|S*|` | 加速比 |
|---|---|---|---|---:|---:|
| `RCV1_p47k_N2000_Raw` (`47,236`, `1.8`) | `4.08s` / `57` / `1.78e-10` / `3028 MB` | `2,239` (`72.3%` / `95.3%`) | `46.04s` / `1.04e-06` (`c=False`) / `1681 MB` | `True` | `11.29×` |
| `RCV1_p13845_N2000_Corr_OffDiag` (`13,845`, `0.75`) | `2.14s` / `374` / `2.46e-10` / `1607 MB` | `13,845` (`0.0%` / `0.0%`) | `81.71s` / `2.23e-03` (`c=False`) / `26773 MB` | `True` | `38.19×` |
| `PBMC3k_p13714_Raw` (`13,714`, `2.9`) | `6.56s` / `118` / `3.78e-09` / `1677 MB` | `1,280` (`46.8%` / `90.7%`) | `18.89s` / `7.13e-07` (`c=True`) / `914 MB` | `True` | `2.88×` |
| `PBMC3k_p13714_Corr_OffDiag` (`13,714`, `0.55`) | `19.48s` / `58` / `7.12e-09` / `1658 MB` | `13,714` (`0.0%` / `0.0%`) | `52.63s` / `1.35e-02` (`c=False`) / `26416 MB` | `True` | `2.70×` |
| `Gisette_p5000_N1000_Raw` (`5,000`, `2.0`) | `5.00s` / `18` / `3.46e-09` / `643 MB` | `856` (`67.4%` / `82.9%`) | `3.20s` / `7.95e-08` (`c=True`) / `265 MB` | `True` | `0.64×` |
| `Arcene_p10k_N100_Calibrated` (`10,000`, `8.0`) | `41.21s` / `163` / `1.15e-07` / `612 MB` | `229` (`93.3%` / `97.7%`) | `23.92s` / `6.50e-07` (`c=True`) / `34 MB` | `True` | `0.58×` |
| `Dorothea_p100000_N1150_Raw` (`100,000`, `6.071`) | `1.04s` / `9` / `1.52e-10` / `3461 MB` | `662` (`85.8%` / `99.3%`) | `2.16s` / `7.69e-08` (`c=True`) / `2058 MB` | `True` | `2.08×` |
| `20Newsgroups_p130107_N2000_Raw` (`130,107`, `25.0`) | `87.01s` / `69` / `2.11e-04` / `7095 MB` | `203` (`90.6%` / `99.8%`) | `45.29s` / `3.09e-06` (`c=False`) / `3981 MB` | `True` | `0.52×` |

### 2.4 Block R4 (A4)：显存清零重测（`StdCorr p=2k..8k`）与同算法 `inexact=True` 无超时 CPU32 对拍

| 案例 | `Pure A100` 时间 / `gap` / 认证 | 洁净峰值显存 (`A` 输入) | 同算法 `CPU32` 时间 (`conv`, `to`) | 同算法 GPU vs CPU32 |
|---|---|---:|---:|---:|
| `StdCorr_OffDiag_p2k` (`p=2,000`) | `11.94s` / `3.50e-10` / `Tier-1 (Det. Gersh+Schur)` | `152.9 MB` (`17.3 MB`) | `110.84s` (`c=True`, `to=False`) | `9.28×` |
| `StdCorr_OffDiag_p4k` (`p=4,000`) | `1.22s` / `3.35e-10` / `Tier-1 (Det. Gersh+Schur)` | `548.8 MB` (`26.6 MB`) | `20.55s` (`c=True`, `to=False`) | `16.91×` |
| `StdCorr_OffDiag_p8k` (`p=8,000`) | `10.39s` / `4.35e-11` / `Tier-1 (Det. Gersh+Schur)` | `876.2 MB` (`44.8 MB`) | `84.98s` (`c=True`, `to=False`) | `8.18×` |
| `Synth_p20k_N1000_k4` (`p=20,000`) | `1.90s` / `1.82e-09` / `Tier-1 (Det. Gersh+Schur)` | `1274.7 MB` (`160.9 MB`) | `48.60s` (`c=True`, `to=False`) | `25.56×` |
| `RCV1_Corr_OffDiag_lam0.75` (`p=13,845`) | `2.33s` / `2.46e-10` / `Tier-1 (Det. Gersh+Schur)` | `1607.5 MB` (`219.4 MB`) | `182.20s` (`c=False`, `to=True`) | `78.23×` |

## 3. 历史冻结基线完整核查表（`part0_schurlift_checks.json` & `part1_schurlift_main.json` 零修改，修复 A4 全部 5 处披露偏差）

### 3.1 Part 0 Check 1：Clarabel IPM 对拍（完整披露 `pass_1e9=False` 项及根因）

| 基准 (`k`, $\lambda$) | Clarabel 间隙 | `SchurLift` 间隙 | `p_err` vs Clarabel | `pass_1e9` | 弱对偶 |
|---|---:|---:|---:|---:|---:|
| `Pitprops p=13` (`k=2`, `lam=0.05`) | `3.71e-08` | `2.43e-15` | `2.12e-08` | `False` | `True` |
| `Pitprops p=13` (`k=2`, `lam=0.15`) | `9.75e-13` | `9.35e-14` | `6.94e-13` | `True` | `True` |
| `Pitprops p=13` (`k=2`, `lam=0.3`) | `6.64e-09` | `1.16e-13` | `5.33e-09` | `False` | `True` |
| `Pitprops p=13` (`k=3`, `lam=0.15`) | `3.93e-12` | `1.40e-14` | `3.28e-12` | `True` | `True` |
| `Spiked p=30` (`k=3`, `s*=18`) | `5.06e-08` | `1.56e-14` | `5.78e-08` | `False` | `True` |

### 3.2 Part 0 Check 2：固定精确 $S^*$ 对偶提升去混淆（含 `1.00×` 边界诚实全披露）

| 基准 (`|S*|/p`) | `NaiveClip` 间隙 | `Veto1j_1行` 间隙 | `AltProj3` 间隙 | `SchurLift` 间隙 | 收紧 vs `Naive` / `AltProj3` |
|---|---:|---:|---:|---:|---:|
| `Spiked_p150_k3_Clean` (`27/150`) | `5.30e-05` | `3.27e-05` | `1.81e-06` | `1.13e-13` | `4.68e+08×` / `1.60e+07×` |
| `GeneModules_p200_k3` (`29/200`) | `3.49e-05` | `1.44e-02` | `7.83e-07` | `5.89e-13` | `5.92e+07×` / `1.33e+06×` |
| `Spiked_p200_k4_p_gt_N` (`38/200`) | `1.18e-03` | `1.15e-03` | `3.05e-04` | `1.32e-04` | `8.99e+00×` / `2.32e+00×` |
| `Spiked_p200_k3_DenseBg` (`24/200`) | `2.23e-04` | `1.19e-04` | `1.25e-05` | `5.53e-07` | `4.04e+02×` / `2.26e+01×` |
| `Spiked_p200_k3_LowLam` (`45/200`) | `6.10e-03` | `2.68e-03` | `4.79e-04` | `4.32e-05` | `1.42e+02×` / `1.11e+01×` |
| `Standardized_Corr_p200_k3` (`27/200`) | `3.20e-05` | `1.42e-12` | `1.92e-06` | `1.42e-12` | `2.25e+07×` / `1.35e+06×` |
| `OffDiagOnly_p200_k3` (`22/200`) | `1.61e-13` | `1.27e-02` | `1.61e-13` | `1.61e-13` | `1.00e+00×` / `1.00e+00×` |

### 3.3 Part 1 Block A：全 12 行标准 Roofline（含 `s=101/102/103` 与 `dense_a100_admm` + `dense_a100_rhpdhg` 双稠密基线）

| `p` / `seed` | `Pure A100` (`gap`, `Tier`) | `Hybrid` | `CPU32` | `Dense ADMM` (`c`, `gap`) | `Dense rHPDHG` (`c`, `gap`) | Pure vs 最快 Dense | 峰值显存 (Ours / Dense) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `p=1,000` `s=101` | `1.84s` (`4.39e-10`, `Tier-1 (Det. Gersh+Schur)`) | `0.50s` | `3.22s` | `10.67s` (`True`, `7.97e-07`) | `17.77s` (`True`, `3.32e-07`) | `5.79×` | `53` / `168 MB` |
| `p=1,000` `s=102` | `5.49s` (`5.61e-09`, `Tier-1 (Det. Gersh+Schur)`) | `1.92s` | — | `35.48s` (`False`, `5.70e-06`) | `35.19s` (`False`, `1.23e-06`) | `6.41×` | `90` / `191 MB` |
| `p=1,000` `s=103` | `0.70s` (`2.28e-09`, `Tier-1 (Det. Gersh+Schur)`) | `0.29s` | — | `5.65s` (`True`, `8.00e-07`) | `13.10s` (`True`, `5.14e-07`) | `8.08×` | `89` / `191 MB` |
| `p=2,000` `s=101` | `1.40s` (`7.06e-10`, `Tier-1 (Det. Gersh+Schur)`) | `0.59s` | `4.81s` | `25.99s` (`True`, `8.64e-07`) | `41.09s` (`False`, `2.28e-05`) | `18.61×` | `194` / `646 MB` |
| `p=2,000` `s=102` | `17.73s` (`6.58e-09`, `Tier-1 (Det. Gersh+Schur)`) | `11.41s` | — | `41.13s` (`False`, `8.81e-06`) | `40.84s` (`False`, `6.57e-05`) | `2.30×` | `306` / `722 MB` |
| `p=2,000` `s=103` | `0.49s` (`7.15e-12`, `Tier-1 (Det. Gersh+Schur)`) | `0.26s` | — | `12.40s` (`True`, `8.09e-07`) | `24.45s` (`True`, `4.65e-07`) | `25.06×` | `304` / `722 MB` |
| `p=4,000` `s=101` | `2.24s` (`1.47e-10`, `Tier-1 (Det. Gersh+Schur)`) | `0.79s` | `6.35s` | `46.31s` (`False`, `2.74e-05`) | `48.48s` (`False`, `7.65e-04`) | `20.70×` | `695` / `2532 MB` |
| `p=4,000` `s=102` | `3.02s` (`6.86e-09`, `Tier-1 (Det. Gersh+Schur)`) | `1.11s` | — | `46.30s` (`False`, `1.02e-04`) | `48.49s` (`False`, `1.33e-03`) | `15.33×` | `1147` / `2837 MB` |
| `p=4,000` `s=103` | `0.50s` (`5.09e-10`, `Tier-1 (Det. Gersh+Schur)`) | `0.18s` | — | `30.31s` (`True`, `5.79e-07`) | `48.57s` (`False`, `2.32e-04`) | `61.14×` | `1147` / `2837 MB` |
| `p=8,000` `s=101` | `2.29s` (`1.45e-10`, `Tier-1 (Det. Gersh+Schur)`) | `0.90s` | `7.90s` | `48.12s` (`False`, `3.93e-04`) | `50.53s` (`False`, `1.48e-03`) | `21.00×` | `1461` / `10059 MB` |
| `p=12,000` `s=101` | `2.79s` (`3.36e-10`, `Tier-1 (Det. Gersh+Schur)`) | `1.11s` | `11.69s` | OOM/skip | `65.25s` (`False`, `2.39e-03`) | `23.35×` | `3372` / `22895 MB` |
| `p=16,000` `s=101` | `1.80s` (`5.93e-10`, `Tier-1 (Det. Gersh+Schur)`) | `0.79s` | `15.00s` | OOM/skip | `137.23s` (`False`, `1.90e-03`) | `76.14×` | `5252` / `40377 MB` |

## 4. Stage-0b Block S4：3-Seed `[101, 102, 103]` 超高维扩展与 Sparse CCA

| 基准 | 收敛 (Tier-1 确定性) | `SchurLift` 耗时 (均值±标准差) | 峰值显存 | 对照 (`Dense A100`) |
|---|---:|---:|---:|---:|
| `Synth_p20k_N1000_k4` | `3/3` (`3/3` Tier-1) | `1.63 ± 0.65s` | `1266 MB` | 3-seed matrix-free scaling |
| `Synth_p50k_N1000_k4` | `3/3` (`3/3` Tier-1) | `11.30 ± 8.80s` | `2001 MB` | Dense FP64 `18.6 GB` single matrix (`>56 GB` ADMM OOM) |
| `Synth_p100k_N1000_k4` | `3/3` (`3/3` Tier-1) | `8.15 ± 6.74s` | `3226 MB` | Dense FP64 `74.5 GB` single matrix (OOM) |
| `Synth_p10k_N1000_StdCorr_OffDiag` | `3/3` (`3/3` Tier-1) | `1.59 ± 0.70s` | `1026 MB` | 3-seed `0%` static screening (`StdCorr`) |
| `Sparse CCA p=4,000` (`0%` 静态筛) | `3/3` (Tier-2 FP64) | `1.83 ± 1.37s` | `336 MB` | `25.69 ± 0.27s` (`0/3` conv, `2421 MB`, **`20.6×`**) |
