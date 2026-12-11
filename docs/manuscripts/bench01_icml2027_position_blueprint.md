# ICML 2027 Position Paper Blueprint (SAC 5-Point Verified, 0-GPU)

> **标题**：*Position: Modern Robot Manipulation Benchmarks Measure Everything Except Policy Selection — A Forensic Audit of Eight Suites (2024–2026)*  
> **目标**：ICML 2027 **Position Paper Track**（0-GPU 第 3 篇独立投稿，正文严格 ≤ 8 页 + Impact Statement + References + Appendix）  
> **SAC 5 项 P0/P1 修复状态**：✅ `P0-1` 平局感知 Top-1 统计、`P0-2` RQ1/RQ2 逐位对齐、`P0-3` 纯无参 RoboDojo（删除不显著 `w_Prec`）、`P1-1` 程序直采 `2611.37509` 留一表与跨轴残差、`P1-2` 精确 `task-stratified two-sample Wald test`（并排池化 SE 防 Jensen 质疑）全部核验通过！  
> **溯源资产**：[run_eight_bench_forensic_audit.py](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/bench01_rank_inversion_dafc/run_eight_bench_forensic_audit.py) | [eight_bench_forensic_audit.json](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/bench01_rank_inversion_dafc/results/eight_bench_forensic_audit.json) | [bench_selection_audit.py](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/bench01_rank_inversion_dafc/bench_selection_audit.py)

---

## 一、论文 4 张核心主表（与 `eight_bench_forensic_audit.json` 100% 逐位一致）

### Table 1：八大现代具身操作基准（2024–2026）五大选型失效模式全景审计表

| 基准 / 论文 | arXiv ID | 官方乐观指标 | 法医级选型审计（官方 `.tex` 原始表复算） | 选型失效模式 |
|---|---|---|---|---|
| **VISER** | `2605.06311` | Sim-Real $r \approx 0.92$ (`Octo 0.999`, `OpenVLA 0.850`) | **跨策略真机对比对数 = `0`**（全为单策略跨任务）；`Octo` 仅 2 档离散仿真值 (`0.2/0.5`) 强拉直线；`OpenVLA` 剔除低分任务看 Top-3 翻负 **$r=-0.500, \tau=-0.333$**；单任务 $S=10$ MDE = **`36.8 pp`** | **① 跨任务伪相关 + 欠效能** |
| **RoboDojo** | `2607.04434` | `Sim-Avg` vs `RealEval` $r = +0.700$ ($N=10$ 策略 × 18 真机) | 纯无参检验：去 2 个 0 分地板看 `Active-8`：**$\tau: +0.378 \to +0.071$**，`Sim-Precision` **$\tau = 0.000$ (`MMRV 7.93`)**；去锚点 `pi0.5` 看 `Competitor-7`：**翻负 $\tau = -0.238$**；真机 18 任务分层两样本 Wald 检验 **`8/9 (88.9%)`** 相邻名次不可区分（池化同样 `8/9`） | **② 地板虚撑 + ③ 接触失真 + ⑤ 欠效能** |
| **SimplerEnv** | `2405.05941` | Google Robot `VM` 均值 $r = +0.911, \tau = +0.806$ | 剔除 2 弱地板看 `Top-4`：`VA` 均值 **$r: +0.665 \to +0.202, \tau: +0.557 \to +0.163$**；即使像素级 `VM`，`Pick Coke Can` `Top-4` **$\tau: +0.600 \to 0.000$**，接触任务 `Close Drawer` **$\tau: +0.600 \to +0.333$**；逐子任务分层两样本 Wald **`8/9 (88.9%)`** 相邻名次不可区分（池化同样 `8/9`） | **② 地板虚撑 + ⑤ 欠效能** |
| **Sim-Real Recipe** | `2606.10366` | REALM 均值 $\rho = +0.700$ (1,115 DROID 真机) | 真机敏感度剖面 **`Behavior = 1.000` vs `Vision = 0.008`（`125.0×` 主导比）**；`SIMPLER` 夸大 `Vision` 敏感度 **`67.5×`** (`0.540`) 且缺失 `Behavior` 轴；`VLA-Arena` `Vision` 排名 $\tau = 0.00$ | **③ 视觉高估与行为轴缺失** |
| **LIBERO-Pro2.0** | `2610.24587` | 22 静态 + 20 运行时干预，5 顶流模型全测 | `Hold` 冠军 `Cosmos Policy (98.2%)` 进入 `Composed20` 后与 `Hold` 总排名 **$\tau = 0.000$**，总冠军翻转为 `π0.5 (41.6%)`；19 个非零复合场景中**严格易主 `11/19 (57.9%)` + 并列第一 `2/19` (`T05/T06`)**，`Cosmos` 独占仅 **`6/19 (31.6%)`**（单场景均 $\tau=+0.231$）；`Reset` 严格易主 **`6/20 (30.0%)` + 并列 `1/20` (`D08`)** | **④ 非加性复合协议反转** |
| **RoboInF** | `2611.30555` | 8 任务 × 861 同景异令分支，拆报 `JR / TR` | 终态 `TR` 相对指令保真 `JR` 平均虚高 **`+35.5 pp`**（最高 `+100.0 pp`，`OpenWAM Shake bottle 100/0`）；单任务 `TR` vs `JR` 均 $\tau = +0.614$；`Select switch [c2r]` 出现 **`61.8×` 严格反转**（`OpenWAM TR 90.2% > π0.5 80.4%`，但 `JR 1.0% << 61.8%`） | **④ 终态目标混叠** |
| **Meta-Analysis Elo** | `2611.37509` | 单维 Elo 统一 4 基准 44 策略 (395,092 trials) | 留一基准验证排序正确率仅 **`71–85%`**（LIBERO `71%` 且 LogLoss `0.249` 劣于任务均值 `0.248`，SimplerEnv `72%`）；LLM Agents 相对单维 Elo 跨轴残差达 **`21 pts`**（`Open +12 / Mem +4` vs `Prec -7 / LH -9`）；最大单模型失真 `OpenVLA-OFT -38.9 pp`（跨基准 `657 Elo` 落差）；RoboDojo Top-12 SVD **PC1 仅 `63.8%`** | **⑤ 单维标量谱坍缩** |
| **Benchmark Audit** | `2606.04233` | 提出任务分层 Wald 显著性包络 $\delta_\exists, \delta_\forall$ | 采用其单侧 $\alpha=0.05$ **任务分层两样本 Wald 检验**揭示：即便去除池化方差 Jensen 高估，RoboDojo-RealEval 与 SimplerEnv Top-4 仍有 **`8/9 (88.9%)`** 相邻名次不可区分，`VISER (S=10)` MDE 达 `36.8 pp` | **⑤ 榜单统计效能赤字** |

### Table 2：竞争区去地板效应与任务分层两样本 Wald 检验（Pool vs Stratified SE）
- RoboDojo (`N=10 → 8 → 7`)：`Sim-Avg` $\tau: +0.378 \to +0.071 \to -0.238$；`Sim-Prec` $\tau: +0.333 \to 0.000 \to -0.238$；18 任务分层两样本 SE 普遍比池化 SE 紧 `15–24%`（如 `#1 vs #2`: `3.15 → 2.56 pp`, `#2 vs #3`: `2.47 → 1.87 pp`），但相邻不可区分率仍维持 **`8/9 (88.9%)`**。
- SimplerEnv Google Robot (`N=6 → 4`)：`VA` 宏观均 $\tau: +0.557 \to +0.163$；`VM Pick Coke Can` $\tau: +0.600 \to 0.000$；子任务分层两样本 Wald 相邻不可区分率仍为 **`8/9 (88.9%)`**。

### Table 3：协议与指标维度反转（逐位对齐 `eight_bench_forensic_audit.json`）
- **LIBERO-Pro2.0 `Hold` vs `Composed20`**：
  - `Hold` 均值：`Cosmos Policy 98.17% > FastWAM 94.47% > π0.5 92.73% > Anchor-Align 89.72% > OpenVLA-OFT 48.91%`
  - `Composed20` 均值：`π0.5 41.62% > Cosmos Policy 39.75% > OpenVLA-OFT 35.42% > Anchor-Align 29.09% > FastWAM 24.20%`
  - 总体 Kendall $\tau = \mathbf{0.000}$，19 非零场景中**严格易主 `11/19 (57.9%)` + 并列第一 `2/19` (`T05/T06`)**，`Cosmos` 独占仅 `6/19`；`Reset` 严格易主 `6/20 (30.0%)` + 并列 `1/20` (`D08`)。
- **RoboInF `TR` vs `JR`**：均差 `+35.5 pp`（最高 `+100.0 pp`），`π0.5 vs OpenWAM` 出现 `3/16` 严格反转。

### Table 4：为什么事后统计补丁救不了前端失真（诚实纳入我方实测反证 `FALS-09/10`）
- 汇报 `N=20` 真实 3D `Lift/Can/Square` 零参数 16-rollout 物理探针反面实证（二项 SE $\pm 12.5\%$ 放大排序噪声，`Lift/Can` MMRV 恶化至 `43.9/42.7`，`Square` Bootstrap $p=0.417$ 不显著）与 `LIBERO-10` 运行时相位路由止损证据，强力论证**必须从前端执行 5-Point Selection-Valid Benchmark Protocol**。
