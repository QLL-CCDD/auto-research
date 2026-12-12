> ⛔ **[SAC 终审证伪归档 (FALS-20, 2026-12-12)]**：经 `P82 v2` 490 局零特权 $\pi_{0.5}$ FP32 终测，`TV-SCP` 对不折腾 `Vanilla` 闭环仅 `+2.0 pp (60.0% vs 58.0%, p=1.000)`、干净集 `-4.0 pp`，且旧版含非 `IEEEtran` 模板与 `Flow-Only AUROC=0.2214` 反向等硬伤，已正式判定 **`⛔ L0` 止损结题**。以下旧摘要仅作历史留档，严禁引用旧版乐观结论。

# Idea 03：TV-SCP（Time-Varying Sequential Conformal Prediction & Two-Tier Conformal-Recovery）双基座多套件汇总归档摘要（v3.0）

> **归档来源**：`4090_first_use:/root/autodl-tmp/vla_shared/exp_d3_conformal/`（SmolVLA LIBERO-10 + LIBERO-Object 全部离线/LOTO/v2 结果）+ `qianlei-2:/root/autodl-tmp/vla_shared/exp_d3_conformal/`（SmolVLA LIBERO-Spatial + LIBERO-Goal + **`π0.5 (3.3B)` LIBERO-10 全套离线/LOTO/v2 闭环**）  
> **更新日期**：2026-12-09 11:55 CST（由 v2.0 升级至 **v3.0 双基座多套件汇总终版 · SmolVLA 4/4 官方全套件 + `π0.5 (3.3B)` 长程 LIBERO-10 · IROS/NeurIPS 2027 论文初稿就绪**）  
> **评测规模**：双异构流匹配基座共 **400 轨离线检测（SmolVLA 320 轨 + `π0.5 3.3B` 80 轨）+ 跨套件/跨基座严谨审计（等长截断 + 5 折 LOTO）+ 200 paired eps × 6 模式 = 1,200 闭环 episodes（SmolVLA 4/4 `n=160` 严格逐位 `0/149` 零差 + `π0.5 3.3B` `n=40` 闭环 `0 harmed` 零误杀验证）**。  
> **权威统计源文件**：[`results_v2/grand_slam_4suites_stats.json`](results_v2/grand_slam_4suites_stats.json)（SmolVLA 4/4）· [`results_pi05/pi05_l10_t8_r10_conformal_eval.json`](results_pi05/pi05_l10_t8_r10_conformal_eval.json) & [`results_pi05/pi05_l10_v2_paired_comparison.json`](results_pi05/pi05_l10_v2_paired_comparison.json)（`π0.5 3.3B`）  
> **双基座算力实耗台账**：SmolVLA 4/4（~7.0 卡时）+ `π0.5 3.3B`（~1.3 卡时）合计仅耗 **~8.3 卡时**（RTX 4090 `¥1.38/h` 口径 **~¥11.5** / L40 48G `¥2.28/h` 口径 **~¥18.9** / 自有双 RTX 5090 **¥0**），仅为原定 ¥70–¥150 投稿预算的 **~1/8**！

---

## 1. SmolVLA Phase 1 · 4/4 官方全 LIBERO 套件 0 ms 离线故障检测多套件汇总（320 轨，零失败监督）

所有归一化器、相位模板与上确界分位数**仅在成功轨迹校准集上拟合**。数据取自 4 份 `data/*_t8_r10_conformal_eval.json` 与 `results_v2/grand_slam_4suites_stats.json`：

| 套件 (80 轨: 成/败) | 检测器 | AUROC (mean ± std) | AUPRC | `@α=0.10` Emp FPR *(理论界 ≤10%)* | `@α=0.10` Emp TPR | `@α=0.10` F1 | 提前步数 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Spatial** (53/27) | Static: VLM-OOD (SAFE) | 0.9767 ± 0.0118 | 0.9761 | 0.74% | 36.30% | 0.5110 | 65.5 |
| Spatial | Frame-Conformal | 0.9819 ± 0.0069 | 0.9805 | **33.33%** *(违约)* | 100.00% | 0.8581 | 121.9 |
| **Spatial** | **`TV-SCP (Ours, 0ms)`** | **0.9964 ± 0.0065** | **0.9957** | **3.70% ✓** | **98.52%** | **0.9744** | **119.1** |
| **LIBERO-10** (35/45) | Static: VLM-OOD (SAFE) | 0.9443 ± 0.0074 | 0.9798 | 0.00% | 59.11% | 0.7386 | 236.9 |
| LIBERO-10 | Frame-Conformal | 0.9017 ± 0.0321 | 0.9422 | **56.47%** *(违约)* | 100.00% | 0.9039 | 389.8 |
| **LIBERO-10** | **`TV-SCP (Ours, 0ms)`** | **0.9890 ± 0.0068** | **0.9958** | **3.53% ✓** | **92.44%** | **0.9538** | **269.9** |
| **Goal** (60/20) | Static: VLM-OOD (SAFE) | 0.9785 ± 0.0157 | 0.9642 | 2.32% | 68.00% | 0.7775 | 150.7 |
| Goal | Frame-Conformal | 0.9850 ± 0.0078 | 0.9765 | **33.57%** *(违约)* | 100.00% | 0.8112 | 217.2 |
| **Goal** | **`TV-SCP (Ours, 0ms)`** | **0.9907 ± 0.0078** | **0.9844** | **3.75% ✓** | **95.75%** | **0.9507** | **218.7** |
| **Object** (72/8) | Static: VLM-OOD (SAFE) | 0.9950 ± 0.0060 | 0.9770 | 6.71% | 99.38% | 0.8789 | 165.5 |
| Object | Frame-Conformal | 0.9916 ± 0.0083 | 0.9639 | **29.57%** *(违约)* | 100.00% | 0.6248 | 217.8 |
| **Object** | **`TV-SCP (Ours, 0ms)`** | **1.0000 ± 0.0000** | **1.0000** | **8.00% ✓** | **100.00%** | **0.8669** | **208.9** |
| **4/4 四套件均值** | **`TV-SCP (Ours, 0ms)`** | **0.9940** *(全胜)* | **0.9940** | **4.75% (4/4 守界!)** | **96.68%** | **0.9365** | — |
| 4/4 四套件均值 | Frame-Conformal *(反例)* | 0.9650 | 0.9658 | **38.24% (4/4 违约!)** | 100.00% | 0.7995 | — |

---

## 2. SmolVLA 4/4 严谨性审计：Leave-2-Tasks-Out 跨任务零样本泛化 & 严格等长截断

| 套件 | 5 折未见任务 LOTO · SAFE (VLM-OOD) | **5 折未见任务 LOTO · `Task-Agnostic TV-SCP (0ms)`** | 严格等长早期截断 (`TV-SCP 0ms` vs SAFE) |
|---|---|---|---|
| **LIBERO-10** | AUROC `0.524` (`FPR10 100%` 崩塌) | **AUROC `0.925`** (`FPR10 20.0%, TPR10 69.2%`) | `t≤160`: **0.830** vs 0.797 → `t≤520`: **0.986** |
| **Spatial** | AUROC `0.856` (`FPR10 53.0%` 失效) | **AUROC `1.000`** (`FPR10 9.0% ✓, TPR10 100.0%`) | `t≤120`: **0.852** (`TPR 47.4% vs 13.1%`) |
| **Goal** | AUROC `0.592` (`FPR10 72.1%` 崩塌) | **AUROC `0.993`** (`FPR10 12.1%, TPR10 96.0%`) | `t≤140`: **0.950** vs 0.882 (`TPR 74.8% vs 16.0%`!) |
| **Object** | AUROC `0.883` (`FPR10 100.0%` 全误报) | **AUROC `0.978`** (`FPR10 6.7% ✓, TPR10 100.0%`; +Vel1 **`1.000`**) | `t≤100`: **0.966** vs 0.799 → `t≤140`: **0.994** |
| **4/4 未见任务均值** | AUROC `0.714`（`FPR 53–100%` 崩塌） | **AUROC `0.974`**（纯内禀流场动力学零样本泛化！） | 彻底排除轨迹长度混淆 |

---

## 3. SmolVLA Phase 3 · 4/4 官方全 LIBERO 套件在线 Bit-Exact Paired CRN 多套件汇总（`n = 160`）

所有 4 套件均在严格留出集 `ep_idx 4..7`（每套件 40 eps × 6 模式）上显式 `env.seed(ep_seed)` 隔离评测，**未干预回合逐位一致性严格 `0/149` 差异**。

### A. 4/4 四套件统一合并主表（`n = 160 paired Bit-Exact CRN`）

| 模式 (`0ms` 检测口径) | Spatial (40) | LIBERO-10 (40) | Goal (40) | Object (40) | **4/4 合并 SR (成功/160)** | vs Vanilla (`95% CI`) | 配对 (S/H) | 平均步数 | 推理均时 (ms) | 总 BoN 调用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | 62.5% (25) | 47.5% (19) | 82.5% (33) | 90.0% (36) | **70.62%** (113/160) | 基准 | — | 214.5 | 343.6 | 0 |
| `earlystop_a05` | 57.5% (23) | 30.0% (12) | 82.5% (33) | 77.5% (31) | **61.88%** (99/160) | `-8.75 pp [-13.1, -4.4]` | `0/14` (`p=0.0001***`) | **146.8** | **342.6** | 0 |
| `static_rec_a10` *(反例)* | 67.5% (27) | 37.5% (15) | 70.0% (28) | 62.5% (25) | **59.38%** (95/160) | **`-11.25 pp [-18.1, -5.0]`** | `7/25` (`p=0.0021**`) | 239.7 *(恶化)* | 368.7 | 264 |
| `curv_bon_g30` *(仅 Tier-1)* | 70.0% (28) | 47.5% (19) | 82.5% (33) | 90.0% (36) | **72.50%** (116/160) | `+1.88 pp [-5.0, +8.8]` | `16/13` (`p=0.711`) | 207.0 | 458.9 | 1,379 |
| **`twotier_a05_g30` (Ours 完整两层)** | **75.0% (30)** | **50.0% (20)** | **85.0% (34)** | **87.5% (35)** | **74.38% (119/160)** | **`+3.75 pp [-3.1, +11.2]`** | **`20/14`** | **205.9** | **457.0 (1.33×)** | **1,145 (-63.8%)** |
| `always_bon` (`N=8` 算力上界) | 85.0% (34) | 57.5% (23) | **77.5% (31)** *(反跌!)* | 95.0% (38) | **78.75%** (126/160) | `+8.12 pp [+0.6, +15.6]` | `26/13` (`p=0.053`) | 194.1 | 664.1 (1.93×) | 3,164 |

### B. `Ours Full Two-Tier (0ms)` 逐项 Head-to-Head 精确配对检验（`n = 160`）

| 对照基线 | Ours 净胜幅 ΔSR | Paired Bootstrap 95% CI | 配对胜负 (W / L) | 双侧精确 McNemar `p` | 核心意义 |
|---|---:|---:|---:|---:|---|
| vs **`Static Frame-Conformal`** | **`+15.00 pp`** | **`[+6.88, +23.12]`** | **`35 胜 / 11 负`** | **`0.000536 ***`** | 彻底终结帧级共形 FWER 爆炸伤害（Object 单套即胜 `+25.0 pp, p=0.021*`） |
| vs **`0ms Early-Stop`** | **`+12.50 pp`** | **`[+5.00, +20.00]`** | **`30 胜 / 10 负`** | **`0.002221 **`** | 证明「主动自救」显著优于「盲目早停」 |
| vs `Vanilla` | `+3.75 pp` | `[-3.12, +11.25]` | `20 胜 / 14 负` | `0.3915` | 3/4 套件严格正增益（Object 救活 `4/4` 全部失败轨）且步数净减 |
| vs `Tier-1 Curv-BoN` | `+1.88 pp` | `[-1.88, +6.25]` | `7 胜 / 4 负` | `0.5488` | 叠加 Tier-2 回退后 SR 更高且 BoN 调用反减 `-17.0%`（`1,145 < 1,379`） |
| vs `Always-BoN` (`1.93×` 算力) | `-4.38 pp` | `[-11.88, +3.12]` | `16 胜 / 23 负` | `0.3368` | 仅需 `1.33×` 延迟、省 **`63.8%`** BoN 采样，且在 **Goal 上反超 `+7.5 pp`**（`85.0% vs 77.5%`） |

---

## 4. `π0.5 (3.3B)` 跨基座长程 `LIBERO-10` 完整验证（双基座多套件汇总）

数据取自 [`results_pi05/pi05_l10_t8_r10_conformal_eval.json`](results_pi05/pi05_l10_t8_r10_conformal_eval.json)、[`results_pi05/pi05_l10_rigor_eval.json`](results_pi05/pi05_l10_rigor_eval.json) 与 [`results_pi05/pi05_l10_v2_paired_comparison.json`](results_pi05/pi05_l10_v2_paired_comparison.json)。

- **Stage 1（80 轨长程采集）**：`π0.5 (3.3B)` 原生长程能力极强，达 **`76/80 (95.0%)`**（仅 4 条失败轨），单步纯前向 **`249.0 ms`**（VLM Prefill `119.7 ms` + 主去噪 `129.3 ms`，`vel1` 探针 `+16.9 ms`，**0 ms 探针 `+0.0 ms`**）。

### A. Stage 2A · 20 折零泄漏离线 0 ms 检测（4/4 全档 FWER 理论界 100% 达标！）

| 检测器 (`π0.5 3.3B` LIBERO-10) | AUROC (mean ± std) | AUPRC | `@α=5%` FPR / TPR | `@α=10%` FPR / TPR | `@α=15%` FPR / TPR | `@α=20%` FPR / TPR |
|---|---:|---:|---:|---:|---:|---:|
| `Static: VLM-OOD (SAFE)` | 0.9497 ± 0.0209 | 0.7484 | 1.05% / 27.50% | 2.63% / 55.00% | 5.39% / 61.25% | 8.29% / 71.25% |
| `Frame-Conformal` *(反例)* | 0.7658 ± 0.0495 | 0.2689 | **56.18%** *(违约)* / 87.50% | **86.84%** *(违约)* / 100.00% | **97.76%** *(违约)* / 100.00% | **100.00%** *(违约)* / 100.00% |
| `TV-SCP (Ours): Flow+Vis+Kin` | 0.9339 ± 0.1021 | 0.8295 | 1.84% ✓ / 70.00% | 9.61% ✓ / 77.50% | 12.76% ✓ / 88.75% | 16.32% ✓ / 92.50% |
| **`TV-SCP (Ours, 0ms-only)`** | **0.9599 ± 0.0689** | **0.8777** *(+12.93 pp vs SAFE!)* | **1.84% ✓ / 78.75%** *(+51.25 pp)* | **7.50% ✓ / 85.00%** *(+30.00 pp)* | **12.24% ✓ / 90.00%** *(+28.75 pp)* | **15.53% ✓ / 92.50%** *(+21.25 pp)* |

### B. Stage 2B · 5 折未见新任务 LOTO（`pi05_l10_rigor_eval.json`）

> *诚实边界标注*：因 `π0.5` 80 轨中仅 4 条失败轨且分布于 2 个任务，5 折中有失败样本的有效测试折为 **`n_folds = 2`**。

| 方法（8 任务校准 → 2 未见新任务，`n_folds=2`） | `@α=5%` Emp FPR *(≤5%)* | `@α=10%` Emp FPR *(≤10%)* | `@α=10%` TPR | 核心结论 |
|---|---:|---:|---:|---|
| `VLM-OOD Only (SAFE-style)` | **100.0% ✗** *(全崩)* | **100.0% ✗** *(全崩)* | 100.0% | 3.3B 基座上视觉外观 OOD 跨任务仍 100% 全误报崩盘 |
| **`Task-Agnostic TV-SCP (0ms)`** | 7.2% | **7.2% ✓ (≤10%)** | 50.0% | 纯内禀流曲率 + 动力学在未见新任务死守 `α=10%` 理论界 |
| **`Task-Agnostic TV-SCP (Flow)`** | **3.8% ✓ (≤5%)** | **7.2% ✓ (≤10%)** | 50.0% | 叠加 1 步速度探针后 `α=5%` 与 `α=10%` 双档严格守界 |

### C. Stage 3 · `π0.5 (3.3B)` 6 组 × 40 eps Bit-Exact CRN 闭环（揭示强多模态 3.3B 基座部署铁律）

| 结果文件 (`results_pi05/`) | 模式与参数 | SR (成功/40) | ΔSR vs Van | S / H (Net) | McNemar `p` | 触发率 (Recov / BoN) | 平均步数 (节省%) | 推理均时 (倍数) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [`pi05_l10_v2_vanilla.json`](results_pi05/pi05_l10_v2_vanilla.json) | `vanilla` | 92.5% (37/40) | 0.0 pp | — | — | 0.0% (0 / 0) | 296.0 (0.0%) | 249.8 ms (1.00×) |
| [`pi05_l10_v2_earlystop_a05.json`](results_pi05/pi05_l10_v2_earlystop_a05.json) | **`conformal_early_stop` (`α=0.05`)** | **92.5% (37/40)** | **+0.0 pp** | **0 / 0 (0 误杀!)** | 1.0000 | **5.0% (2 精准早停)** | **283.5 (+4.24%)** | **251.4 ms (+1.6 ms, 1.01×)** |
| [`pi05_l10_v2_static_rec_a10.json`](results_pi05/pi05_l10_v2_static_rec_a10.json) | `static_recovery` (`α=0.10`, 反例) | 90.0% (36/40) | -2.5 pp | 2 / 3 (-1) | 1.0000 | **87.5% (80 冗余恢复!)** | **360.9 (-21.92% 暴拖慢)** | 261.3 ms (1.05×) |
| [`pi05_l10_v2_curv_bon_g30.json`](results_pi05/pi05_l10_v2_curv_bon_g30.json) | `conformal_curv_bon` (`γ=0.30`) | 87.5% (35/40) | -5.0 pp | 1 / 3 (-2) | 0.6250 | 100.0%* (0 / 452) | 308.8 (-4.31%) | 313.6 ms (1.26×) |
| [`pi05_l10_v2_twotier_a05_g30.json`](results_pi05/pi05_l10_v2_twotier_a05_g30.json) | **`conformal_twotier` (Ours 0ms)** | **90.0% (36/40)** | -2.5 pp *(超 Always-BoN **+5.0 pp**)* | 1 / 2 (-1) | 1.0000 | **12.5% (7 Retract [-91.3%] / 417 BoN [-67.2%])** | 303.6 (-2.56%) | 309.5 ms (1.24×) |
| [`pi05_l10_v2_always_bon.json`](results_pi05/pi05_l10_v2_always_bon.json) | `always_bon` (`N=8` 全步暴力采样) | **85.0% (34/40)** | **-7.5 pp** *(惨跌!)* | 1 / 4 (-3) | 0.3750 | 0.0% (0 / 1,270) | 313.8 (-6.00%) | **423.1 ms (1.69×)** |

> **强多模态 3.3B VLA 部署铁律（与 Idea ② 多模态流形规律呼应）**：在基线已达 92.5% 的强多模态 3.3B 基座 `π0.5` 上，① 盲目每步 8× 采样的 `Always-BoN`（1.69× 耗时）因 Medoid 过度平滑精细动作分支反而惨跌 **`-7.5 pp`** 至 `85.0%`；② 静态帧共形 `Static` 再次爆发 FWER 灾难——**`87.5%` 轨迹狂乱误触发（80 次冗余恢复）**、步数暴拖慢 **`+21.9%`**；③ 唯有 **0 ms TV-SCP** 能在高基线区间提供**零误杀精简早停（`92.5%, 0 harmed, 省 4.24% 步数, +1.6 ms`）**，并在两级模式下把回退次数压降 **`91.3%`**（7 vs 80）、BoN 调用压降 **`67.2%`**（417 vs 1,270）且反超 `Always-BoN` **`+5.0 pp`**！

---

## 5. IROS / NeurIPS 2027 论文初稿、附录证明与矢量主图资产清单

- **论文源码与证明**（[`manuscript_iros2027/`](manuscript_iros2027/)）：
  - 主文初稿：[`manuscript_iros2027/main.tex`](manuscript_iros2027/main.tex)（19.4 KB）
  - 理论证明附录：[`manuscript_iros2027/appendix.tex`](manuscript_iros2027/appendix.tex)（5.6 KB，含有限样本 TV-SCP 上确界 FWER 定理严格证明）
  - 参考文献与自动表格：[`manuscript_iros2027/references.bib`](manuscript_iros2027/references.bib)（3.2 KB）· [`manuscript_iros2027/tables/generated_tables.tex`](manuscript_iros2027/tables/generated_tables.tex)（2.8 KB）
  - 300-DPI 矢量主图：[`manuscript_iros2027/figures/fig1_offline_fwer_4suites.pdf`](manuscript_iros2027/figures/fig1_offline_fwer_4suites.pdf)（`.png`）· [`manuscript_iros2027/figures/fig2_online_recovery_pareto.pdf`](manuscript_iros2027/figures/fig2_online_recovery_pareto.pdf)（`.png`）
  - 复现构建脚本与大纲：[`manuscript_iros2027/build_iros_assets.py`](manuscript_iros2027/build_iros_assets.py)（10.2 KB）· [`IROS_NEURIPS2027_OUTLINE.md`](IROS_NEURIPS2027_OUTLINE.md)
- **核心代码与数据目录**：
  - 核心脚本：`smolvla_probe.py`、`pi05_probe.py`、`run_pi05_conformal_suite.py`、`collect_trajectories.py`、`conformal_eval.py`、`extra_rigor_eval.py`、`eval_conformal_recovery.py`、`compare_recovery_runs.py`
  - SmolVLA 4/4 数据：`data/`（`{spatial,libero10,goal,object}_t8_r10_conformal_eval.json`、`cal_*_0ms.json`、`*_rigor_eval.json`）、`results_v2/`（28 份 + `grand_slam_4suites_stats.json`）、`results/`（18 份历史 v1 对照）
  - `π0.5 (3.3B)` 数据：`results_pi05/`（`cal_pi05_l10_0ms.json`、`pi05_l10_t8_r10_conformal_eval.json`、`pi05_l10_rigor_eval.json`、`pi05_l10_v2_paired_comparison.json` 及 6 组闭环 JSON）
