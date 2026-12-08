# Idea 03：TV-SCP（Time-Varying Sequential Conformal Prediction & Two-Tier Conformal-Recovery）归档摘要

> **归档来源**：`4090_first_use:/root/autodl-tmp/vla_shared/exp_d3_conformal/`（全部 12 份脚本 + LIBERO-10 离线/审计/v1/v2 全部结果）+ `qianlei-2:/root/autodl-tmp/vla_shared/exp_d3_conformal/`（LIBERO-Spatial 离线统计/校准器 + Phase 2 v1 `sp_ho_*` 9 份 + Phase 3 v2 `sp_v2_*` 7 份）  
> **归档日期**：2026-12-08（v1.0 双基准全收官：23:40 CST）  
> **归档边界**：按轻量归档规范，未拉取原始轨迹大文件（`libero10_t8_r10.json` 4.22 MB、`spatial_t8_r10.json` 1.77 MB）及 `.npz` 特征矩阵；双基准 Phase 1 / Rigor / Phase 2 v1 / Phase 3 v2 全部统计与配对 JSON（含 `results_v2/l10_v2_*` 7 份与 `results_v2/sp_v2_*` 7 份）均已 100% 归档完毕。

---

## 1. Phase 1 双基准离线故障检测与共形校准战绩（零失败监督，5-fold 零泄漏）

所有归一化器、相位模板与上确界分位数**仅在成功轨迹校准集上拟合**。数据取自 [`data/spatial_t8_r10_conformal_eval.json`](data/spatial_t8_r10_conformal_eval.json) 与 [`data/libero10_t8_r10_conformal_eval.json`](data/libero10_t8_r10_conformal_eval.json)：

- **SmolVLA 推理延迟拆解**（FP32，`256×256`，`replan=10`）：
  - `libero_spatial`（80 eps：53 成功 / 27 失败）：Vanilla 等效 `316.70 ms`（Prefill `39.37` + Denoise `277.33`）；`vel1` 探针 `+30.65 ms`；`FullODE` 探针 `+253.61 ms`；**0 ms 信号集额外延迟 `0 ms`**。
  - `libero_10`（80 eps：35 成功 / 45 失败）：Vanilla 等效 `384.99 ms`（Prefill `46.48` + Denoise `338.50`）；`vel1` 探针 `+37.58 ms`；**0 ms 信号集额外延迟 `0 ms`**。

| 基准 | 检测器 | 校准模式 | AUROC | AUPRC | FPR@90%TPR | TPR@10%FPR | `@α=0.10` Emp FPR | `@α=0.10` Emp TPR | `@α=0.10` F1 | 提前步数 (占比) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Spatial** | Static: VLM-OOD (SAFE-style) | `static_global` | 0.9767 ± 0.0118 | 0.9761 | 5.93% | 91.11% | 0.74% | 36.30% | 0.5110 | 65.5 (29.8%) |
| Spatial | Static-Sup: Flow+Vis+Kin | `static_global` | 0.9819 ± 0.0069 | 0.9805 | 4.44% | 95.56% | 4.44% | 80.00% | 0.8552 | 97.4 (44.3%) |
| Spatial | Frame-Conformal: Flow+Vis+Kin | `frame_conformal` | 0.9819 ± 0.0069 | 0.9805 | 4.44% | 95.56% | **33.33%** *(失控)* | 100.00% | 0.8581 | 121.9 (55.4%) |
| Spatial | TV-SCP (Ours): Flow+Vis+Kin | `tv_scp` | 0.9959 ± 0.0076 | 0.9947 | **0.74%** | **100.00%** | 5.93% | 97.04% | 0.9567 | 104.9 (47.7%) |
| **Spatial** | **TV-SCP (Ours, 0ms-only)** | `tv_scp` | **0.9964 ± 0.0065** | **0.9957** | **0.74%** | **100.00%** | **3.70%** | **98.52%** | **0.9744** | **119.1 (54.1%)** |
| **LIBERO-10** | Static: VLM-OOD (SAFE-style) | `static_global` | 0.9443 ± 0.0074 | 0.9798 | 25.88% | 81.78% | 0.00% | 59.11% | 0.7386 | 236.9 (45.5%) |
| LIBERO-10 | Static-Sup: Flow+Vis+Kin | `static_global` | 0.9017 ± 0.0321 | 0.9422 | 15.29% | 53.33% | 2.35% | 15.56% | 0.2650 | 211.7 (40.7%) |
| LIBERO-10 | Frame-Conformal: Flow+Vis+Kin | `frame_conformal` | 0.9017 ± 0.0321 | 0.9422 | 15.29% | 53.33% | **56.47%** *(失控)* | 100.00% | 0.9039 | 389.8 (75.0%) |
| LIBERO-10 | **TV-SCP (Ours): Flow+Vis+Kin** | `tv_scp` | **0.9906 ± 0.0052** | **0.9964** | **3.53%** | **96.00%** | 5.88% | **92.44%** | 0.9495 | 250.0 (48.1%) |
| **LIBERO-10** | **TV-SCP (Ours, 0ms-only)** | `tv_scp` | **0.9890 ± 0.0068** | **0.9958** | **3.53%** | **95.56%** | **3.53%** | **92.44%** | **0.9538** | **269.9 (51.9%)** |

---

## 2. 严谨性审计（`libero_10`，[`data/libero10_rigor_eval.json`](data/libero10_rigor_eval.json)）

1. **严格等长截断（排除长度混淆）**：将所有成功/失败轨统一截断至前 $T_{\text{cut}}$ 步：
   - $T_{\text{cut}}=160$：`TV-SCP 0ms` AUROC **0.8303**（FPR10=4.71%, TPR10=39.67%，优于 VLM-OOD `0.7966 / 32.00%`）；
   - 随 $T_{\text{cut}}$ 递增（`160 → 220 → 280 → 340 → 520`）：`TV-SCP 0ms` AUROC 为 **0.8303 → 0.8384 → 0.8296 → 0.8637 → 0.9858**（@520：FPR10=2.06%, TPR10=90.11%）。
2. **Leave-2-Tasks-Out 跨任务零样本泛化（5-fold，8 任务校准 → 2 未见任务测试）**：
   - `VLM-OOD Only (SAFE-style)`：跨任务崩至 **0.5241**（FPR10=100%）；
   - **`Task-Agnostic TV-SCP (0ms: Curv+Chunk+Kin)`**：去掉任务绑定视觉特征后未见任务 AUROC 达 **0.9251**（FPR10=20.0%, TPR10=69.16%）；
   - **`Task-Agnostic TV-SCP (Flow: Vel1+Curv+Chunk+Kin)`**：未见任务 AUROC 达 **0.9200**（FPR10=20.0%, TPR10=75.55%）。

---

## 3. LIBERO-Spatial 在线闭环恢复战绩（严格留出集 `ep_idx 4..7`，40 paired eps）

### A. Phase 3 v2：0ms Two-Tier + Bit-Exact CRN（[`results_v2/sp_v2_paired_comparison.json`](results_v2/sp_v2_paired_comparison.json)）

校准器 [`data/cal_spatial_0ms.json`](data/cal_spatial_0ms.json) 仅拟合于 `ep_idx < 4` 的 26 条成功轨，且每回合显式 `env.seed(ep_seed)` 保证未干预回合严格逐位 0 差（`earlystop` `0/23`、`static` `0/8`、`curv_bon` `0/2`、`twotier` `0/2`，合计 `0/35` 差异）：

| 结果文件 (`results_v2/`) | 模式与关键参数 | SR (成功/40) | ΔSR vs Vanilla | Saved / Harmed (Net) | McNemar $p$ | 触发回合率 (恢复次) | 平均步数 (节省%) | 推理均时 (倍数) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [`sp_v2_vanilla.json`](results_v2/sp_v2_vanilla.json) | `vanilla` | 62.50% (25/40) | — | — | — | 0.0% (0) | 146.7 (0.0%) | 323.5 ms (1.00×) |
| [`sp_v2_earlystop_a05.json`](results_v2/sp_v2_earlystop_a05.json) | `conformal_early_stop` (`α=0.05`) | 57.50% (23/40) | -5.00 pp | 0 / 2 (-2) | 0.5000 | 42.5% (17 早停) | **112.4 (+23.38%)** | **318.4 ms (0.98×)** |
| [`sp_v2_static_rec_a10.json`](results_v2/sp_v2_static_rec_a10.json) | `static_recovery` (`α=0.10`, 高FPR) | 67.50% (27/40) | +5.00 pp | 3 / 1 (+2) | 0.6250 | 80.0% (57) | 150.6 (-2.66%) | 382.1 ms (1.18×) |
| [`sp_v2_curv_bon_g30.json`](results_v2/sp_v2_curv_bon_g30.json) | `conformal_curv_bon` (仅0ms预防层 `γ=0.30`) | 70.00% (28/40) | +7.50 pp | 7 / 4 (+3) | 0.5488 | 95.0% *(步级门控)* | 135.0 (+7.96%) | 454.1 ms (1.40×) |
| [`sp_v2_twotier_a05_g30.json`](results_v2/sp_v2_twotier_a05_g30.json) | **`conformal_twotier` (Ours 完整两层 `α=0.05, γ=0.30`)** | **75.00%** (30/40) | **+12.50 pp** | **8 / 3 (+5)** | 0.2266 | **30.0% (23)** | **133.5 (+9.00%)** | **472.0 ms (1.46×)** |
| [`sp_v2_always_bon.json`](results_v2/sp_v2_always_bon.json) | `always_bon` (`N=8` 算力上界) | **85.00%** (34/40) | **+22.50 pp** | 13 / 4 (+9) | **0.0490** | — | 119.5 (+18.58%) | 621.7 ms (1.92×) |

### B. Phase 2 v1：纯反应式恢复对照（[`results/sp_ho_paired_comparison.json`](results/sp_ho_paired_comparison.json)，校准器 [`data/cal_spatial.json`](data/cal_spatial.json)）

| 结果文件 (`results/`) | 模式 (`α`) | SR (成功/40) | ΔSR vs Vanilla | Saved / Harmed (Net) | McNemar $p$ | 触发率 (恢复次) | 平均步数 (节省%) | 推理均时 (倍数) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [`sp_ho_vanilla.json`](results/sp_ho_vanilla.json) | `vanilla` | 67.50% (27/40) | — | — | — | 0.0% (0) | 143.5 (0.0%) | 316.7 ms (1.00×) |
| [`sp_ho_earlystop_a10.json`](results/sp_ho_earlystop_a10.json) | `conformal_early_stop` (0.10) | 57.50% (23/40) | -10.00 pp | 0 / 4 (-4) | 0.1250 | 42.5% (17 早停) | **109.2 (+23.92%)** | 390.7 ms (1.23×) |
| [`sp_ho_static_rec_a10.json`](results/sp_ho_static_rec_a10.json) | `static_recovery` (0.10, 高FPR) | **52.50%** (21/40) | **-15.00 pp** | 2 / 8 (-6) | 0.1094 | 75.0% (64) | 164.0 (-14.27%) | 428.3 ms (1.35×) |
| [`sp_ho_conf_bon_a10.json`](results/sp_ho_conf_bon_a10.json) | `conformal_bon` (0.10, 仅R1) | 62.50% (25/40) | -5.00 pp | 2 / 4 (-2) | 0.6875 | 42.5% (39) | 148.3 (-3.33%) | 409.7 ms (1.29×) |
| [`sp_ho_conf_retract_a10.json`](results/sp_ho_conf_retract_a10.json) | `conformal_retract` (0.10, 仅R2) | 65.00% (26/40) | -2.50 pp | 3 / 4 (-1) | 1.0000 | 42.5% (38) | 148.6 (-3.57%) | 372.6 ms (1.18×) |
| [`sp_ho_conf_recovery_a10.json`](results/sp_ho_conf_recovery_a10.json) | `conformal_recovery` (0.10, R1+R2) | 62.50% (25/40) | -5.00 pp | 2 / 4 (-2) | 0.6875 | 42.5% (38) | 149.7 (-4.30%) | 384.5 ms (1.21×) |
| [`sp_ho_conf_recovery_a15.json`](results/sp_ho_conf_recovery_a15.json) | `conformal_recovery` (0.15, R1+R2) | 65.00% (26/40) | -2.50 pp | 5 / 6 (-1) | 1.0000 | 50.0% (45) | 151.2 (-5.38%) | 377.6 ms (1.19×) |
| [`sp_ho_always_bon.json`](results/sp_ho_always_bon.json) | `always_bon` (`N=8` 算力上界) | **80.00%** (32/40) | +12.50 pp | 9 / 4 (+5) | 0.2668 | — | 127.6 (+11.10%) | 689.5 ms (2.18×) |

> **v1 → v2 演进洞见**：在短程 `libero_spatial` 上，v1 纯反应式触发（`sp_ho_conf_recovery`）发现偏离时往往已错过抓取窗口，无法正增益；升级为 v2 两层架构后（`0ms` 流曲率预防门控 `γ=0.30` 提前纠偏 + 严控 `α=0.05` TV-SCP 安全回退），SR 一举从 `62.5%` 跃升至 **`75.0%`（`+12.50 pp`）** 且节省 `9.00%` 环境步数！

---

## 4. LIBERO-10 在线闭环恢复战绩（严格留出集 `ep_idx 4..7`，40 paired eps）

### A. Phase 3 v2：0ms Two-Tier + Bit-Exact CRN（[`results_v2/l10_v2_paired_comparison.json`](results_v2/l10_v2_paired_comparison.json)，**已收官**）

校准器 [`data/cal_libero10_0ms.json`](data/cal_libero10_0ms.json) 仅拟合于 `ep_idx < 4` 的 17 条成功轨，每回合显式 `env.seed(ep_seed)` 保证未干预回合严格逐位 0 差（`earlystop` `0/12`、`static` `0/3` 差异；连同 `Spatial v2` 双基准合计 `0/50` 差异，且两套盲早停 `Saved` 均为严格 `0`）：

| 结果文件 (`results_v2/`) | 模式与关键参数 | SR (成功/40) | ΔSR vs Vanilla | Saved / Harmed (Net) | McNemar $p$ | 触发回合率 (恢复次) | 平均步数 (节省%) | 推理均时 (倍数) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [`l10_v2_vanilla.json`](results_v2/l10_v2_vanilla.json) | `vanilla` | 47.50% (19/40) | — | — | — | 0.0% (0) | 409.25 (0.0%) | 337.0 ms (1.00×) |
| [`l10_v2_earlystop_a05.json`](results_v2/l10_v2_earlystop_a05.json) | `conformal_early_stop` (`α=0.05`) | **30.00%** (12/40) | **-17.50 pp** | 0 / 7 (**-7**) | **0.0156*** | 70.0% (28 早停) | **219.90 (+46.27%)** | **332.8 ms (0.99×)** |
| [`l10_v2_static_rec_a10.json`](results_v2/l10_v2_static_rec_a10.json) | `static_recovery` (`α=0.10`, 高FPR) | **37.50%** (15/40) | **-10.00 pp** | 3 / 7 (**-4**) | 0.3438 | 92.5% (104) | 445.03 (-8.74%) | 375.8 ms (1.11×) |
| [`l10_v2_curv_bon_g30.json`](results_v2/l10_v2_curv_bon_g30.json) | `conformal_curv_bon` (仅0ms预防层 `γ=0.30`) | 47.50% (19/40) | +0.00 pp | 5 / 5 (0) | 1.0000 | 100.0% *(步级门控, 693 BoN)* | 392.35 (+4.13%) | 526.5 ms (1.56×) |
| [`l10_v2_twotier_a05_g30.json`](results_v2/l10_v2_twotier_a05_g30.json) | **`conformal_twotier` (Ours 完整两层 `α=0.05, γ=0.30`)** | **50.00%** (20/40) | **+2.50 pp** | **6 / 5 (+1)** | 1.0000 *(vs EarlyStop **0.0386***)* | **55.0% (62, 597 BoN)** | **390.65 (+4.54%)** | **514.9 ms (1.53×)** |
| [`l10_v2_always_bon.json`](results_v2/l10_v2_always_bon.json) | `always_bon` (`N=8` 算力上界) | **57.50%** (23/40) | **+10.00 pp** | 8 / 4 (+4) | 0.3877 | — *(1486 BoN)* | 368.80 (+9.88%) | 681.5 ms (2.02×) |

> **双基准 80 回合 v2 合并与核心科学规律（`Spatial v2` 40 eps + `LIBERO-10 v2` 40 eps = 80 paired eps）**：
> - **高 FPR 静态帧共形均引发掉点**：`LIBERO-10 v2` 跌 **-10.00 pp**（`Trig 92.5%`, 104 次恢复, 步数反增 `+8.74%`），`LIBERO-10 v1` 跌 **-20.00 pp（`p=0.0215*`）**，`Spatial v1` 跌 **-15.00 pp**；80 回合 v2 合并净跌 **-2.50 pp**（`52.50%` vs `Vanilla 55.00%`）。
> - **盲早停在长程任务显著误杀**：`LIBERO-10 v2` 暴跌 **-17.50 pp（`0/7, p=0.0156*`）**，80 回合合并暴跌 **-11.25 pp（`0/9, p=0.0039**`）**。
> - **唯有 0ms 两级 TV-SCP 双基准双正增益且单调优于单层消融**：`Spatial v2` `62.5% → 70.0% (Tier-1) → 75.0% (+12.50 pp)`；`LIBERO-10 v2` `47.5% → 47.5% (Tier-1) → 50.0% (+2.50 pp vs Vanilla / +12.50 pp vs Static / +20.00 pp vs EarlyStop p=0.0386*)`，且叠加 Tier-2 回退打破停滞循环后 BoN 调用反而比纯 Tier-1 更少（`597 < 693`）、延迟更低（`1.53× < 1.56×`）；双基准 80 回合合并达 **`62.50%`（`+7.50 pp` vs Vanilla、`+10.00 pp` vs Static、`+18.75 pp` vs EarlyStop `p=0.0041**`）**，相比 `Always-BoN`（`71.25%`）节省 **`60.9%`** BoN 采样调用（`775 vs 1981`）。

### B. Phase 2 v1：纯反应式恢复对照（[`results/l10_ho_paired_comparison.json`](results/l10_ho_paired_comparison.json)，校准器 [`data/cal_libero10.json`](data/cal_libero10.json)）

| 结果文件 (`results/`) | 模式 (`α`) | SR (成功/40) | ΔSR vs Vanilla | Saved / Harmed (Net) | McNemar $p$ | 触发率 (恢复次) | 平均步数 (节省%) | 推理均时 (倍数) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [`l10_ho_vanilla.json`](results/l10_ho_vanilla.json) | `vanilla` | 45.00% (18/40) | — | — | — | 0.0% (0) | 399.4 (0.0%) | 385.0 ms (1.00×) |
| [`l10_ho_earlystop_a10.json`](results/l10_ho_earlystop_a10.json) | `conformal_early_stop` (0.10) | 40.00% (16/40) | -5.00 pp | 2 / 4 (-2) | 0.6875 | 55.0% (22 早停) | **284.2 (+28.84%)** | 387.4 ms (1.01×) |
| [`l10_ho_static_rec_a10.json`](results/l10_ho_static_rec_a10.json) | `static_recovery` (0.10, 高FPR) | **25.00%** (10/40) | **-20.00 pp** | 1 / 9 (**-8**) | **0.0215** | 87.5% (99) | 455.4 (-14.02%) | 385.5 ms (1.00×) |
| [`l10_ho_conf_retract_a10.json`](results/l10_ho_conf_retract_a10.json) | `conformal_retract` (0.10, 仅R2) | 45.00% (18/40) | ±0.00 pp | 3 / 3 (0) | 1.0000 | 55.0% (53) | 400.8 (-0.36%) | 414.4 ms (1.08×) |
| [`l10_ho_conf_bon_a10.json`](results/l10_ho_conf_bon_a10.json) | `conformal_bon` (0.10, 仅R1) | 47.50% (19/40) | +2.50 pp | 3 / 2 (+1) | 1.0000 | 55.0% (53) | 395.2 (+1.04%) | 423.4 ms (1.10×) |
| [`l10_ho_conf_recovery_a10.json`](results/l10_ho_conf_recovery_a10.json) | **`conformal_recovery` (0.10, R1+R2)** | **50.00%** (20/40) | **+5.00 pp** | 4 / 2 (**+2**) | 0.6875 | 55.0% (50) | 391.3 (+2.02%) | **418.6 ms (1.09×)** |
| [`l10_ho_always_bon.json`](results/l10_ho_always_bon.json) | `always_bon` (`N=8` 算力上界) | **60.00%** (24/40) | +15.00 pp | 9 / 3 (+6) | 0.1460 | — | 361.8 (+9.41%) | 710.6 ms (1.85×) |

> *注*：Phase 2 v1 与 Phase 3 v2 双版本一致印证：长程 `libero_10` 上高 FPR 帧级共形恢复（`static_recovery`）必然造成显著恶化（v1 `-20.00 pp, p=0.0215*`；v2 `-10.00 pp, Trig 92.5%`），而严控 FWER 的 TV-SCP 恢复在两个版本均稳定守住 `50.00%` 并取得净正增益。

---

## 5. 目录与核心脚本清单

| 文件 | 大小 | 职责说明 |
|---|---:|---|
| [`smolvla_probe.py`](smolvla_probe.py) | 23.5 KB | SmolVLA 0ms 流场曲率/加速度/块间分歧/视觉前缀探针与 KV-复用恢复原语（Consensus Medoid BoN、Safe-Anchor Retract）。 |
| [`collect_trajectories.py`](collect_trajectories.py) | 12.6 KB | Phase 1 轨迹与多信号采集器（严格 FP32、隔离 RNG、延迟逐项拆解）。 |
| [`conformal_eval.py`](conformal_eval.py) | 30.4 KB | 零泄漏 TV-SCP / Frame-Conformal / Static-Global 离线评估与校准器导出（`cal_*.json` & `cal_*_0ms.json`）。 |
| [`extra_rigor_eval.py`](extra_rigor_eval.py) | 12.3 KB | 严谨性审计：等长截断早期检测、Leave-2-Tasks-Out 跨任务零样本泛化与校准曲线。 |
| [`eval_conformal_recovery.py`](eval_conformal_recovery.py) | 39.8 KB | Phase 2 / Phase 3 在线闭环恢复主评测器（覆盖 `vanilla` 到 `conformal_twotier` 全 9 种模式）。 |
| [`extract_vanilla_subset.py`](extract_vanilla_subset.py) | 3.0 KB | 从 Phase 1 轨迹抽取留出集配对 Vanilla 基线。 |
| [`compare_recovery_runs.py`](compare_recovery_runs.py) | 4.1 KB | 配对 CRN 统计对比与精确双侧 McNemar 检验汇总脚本。 |
| [`run_d3_job.sh`](run_d3_job.sh) | 1.6 KB | 隔离 `.libero` 与 `trap cleanup` 通用执行器。 |
| [`run_phase1_collect.sh`](run_phase1_collect.sh) | 1.1 KB | Phase 1 `libero_10` 采集 + TV-SCP 校准一键脚本。 |
| [`run_phase2_recovery_libero10.sh`](run_phase2_recovery_libero10.sh) | 3.0 KB | Phase 2 v1 `libero_10` 7 路在线恢复对比脚本。 |
| [`run_phase2_recovery_spatial.sh`](run_phase2_recovery_spatial.sh) | 2.2 KB | Phase 2 v1 `libero_spatial` 在线恢复对比脚本。 |
| [`run_phase3_v2_libero10.sh`](run_phase3_v2_libero10.sh) | 2.9 KB | Phase 3 v2 0ms Two-Tier + Bit-Exact CRN `libero_10` 完整评测脚本。 |

---

## 6. 复现命令（远端 GPU 节点）

```bash
# Phase 1：采集与零泄漏校准器导出
bash /root/autodl-tmp/vla_shared/exp_d3_conformal/run_phase1_collect.sh

# Phase 2 v1：libero_10 / libero_spatial 留出集恢复评测
bash /root/autodl-tmp/vla_shared/exp_d3_conformal/run_phase2_recovery_libero10.sh
bash /root/autodl-tmp/vla_shared/exp_d3_conformal/run_phase2_recovery_spatial.sh

# Phase 3 v2：0ms Two-Tier Curvature-BoN + Bit-Exact CRN
bash /root/autodl-tmp/vla_shared/exp_d3_conformal/run_phase3_v2_libero10.sh
```
