# 具身智能 VLA AutoResearch 全线总控看板与实战经验沉淀（56 题零黑户同源版）

> **2026-12-15 归档更正**　[合并题已停止投入](audits/2026-12-15_bench04_closeout/README.md)。下文涉及 BENCH-01 和 BENCH-04 的旧封版、排期与算力授权均已失效。ICML 2027 Position 占用 0/1。

> **最后更新**：2026-12-13 05:02 CST（已与唯一事实源 [`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json) 及 SAC v3.1 零黑户规范严格对齐，全仓共 **56 题**：`L5=5` 只读封版（3 Main + 2 Position）、`L4=0`、`L3=0`、`L2/L1=15` 储备/待机、`⛔ L0=36` 止损/冻结）  
> **数值、硬件与基准铁律**：全线默认严格 **FP32**、不擅自降精度（BF16/FP16）或替换计算库；官方对齐口径 `max_diff = 0.000000`（`agentview` + `robot0_eye_in_hand` 180° 翻转 `[::-1, ::-1]`、`replan_steps=10`、8D 状态）；**授权硬件严格限定为 `l40s-1`（NVIDIA L40S 48GB，统一走 `/workspace/auto_queue` 零空转独占队列，显式传 `--priority <N>`）与 Google Colab Pro+（NVIDIA L4 22.5GB），严禁占用任何 4090 / 5090**；**⛔ 新任务基准禁令（`2026-12-13 02:47 CST` 用户硬指令）**：后续所有新课题/新实验一律**禁止使用 `RoboDojo`**，统一改用 `MetaWorld-MT50 / ManiSkill3 / CALVIN / RoboTwin / RoboMimic / SimplerEnv / RLBench / LIBERO` 等公认公开 3D 基准（历史已验证封存结果维持原状不动）。  
> **外部租卡核算单价**：`RTX 4090 24G ¥1.38/h` · `L40 48G ¥2.28/h` · `L40S 48G (24 vCPU) ¥2.78/h` · `A100 80G ¥5.99/h`。

---

## 一、2027 顶会投稿接力路线图（5 篇 `L5` 封版：3 Main + 2 Position · `L4=0` · 3 项 `L1_STAGED` 接力）

| 波次 | 目标会议 | 截稿节点 | 主攻方向与当前核实状态 |
|---|---|---|---|
| **第一波（1 月 · Main）** | **ICML 2027 Main Track** | 摘要 2027-01-14 / 全文 2027-01-22 | **🔒 SAC 终审绿灯封版（2 篇 Main 只读保护区）**：<br>① **Idea ⑥ `One Step Is Better Than Ten`**（`commit 5dcf711`，`ideas/idea06_flow_tts/manuscript_icml2027/main.pdf`，720 对 3-Seed `K2_zero 86.94%` vs `K10 80.56%`, `+6.39 pp, p=1.64×10⁻⁵`）；<br>② **Idea ② `Ada-RTC / Flow-Stitch`**（`commit 77d7f31`，`ideas/idea02_adartc/manuscript_icml2027_official/main.pdf`，L40S FP32 公平 `Online-d PI-RTC` `starv=0` 等权 `n=240`：`20Hz 72.1%` vs `PI-RTC 30.8% (+41.3 pp)` & `Vanilla 62.1% (+10.0 pp)`；`10Hz 79.2%` vs `PI-RTC 60.4% (+18.8 pp)` & `Vanilla 72.1% (+7.1 pp)`）。 |
| **第一波（1 月 · Position）** | **ICML 2027 Position Track** | 摘要 2027-01-14 / 全文 2027-01-22 | **🔒 SAC 终审绿灯封版（2 篇 0-GPU 只读保护区，Position 2/2 圆满封箱）**：<br>① **`BENCH-01 Position`**（`commit 7a67d0a`，`experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`，8 套官方 arXiv 源码法医审计）；<br>② **`BENCH-04 Position (WM-EvalCard)`**（`SEALED_VAULT #4`，`experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position/main.pdf`，SHA-256 `8ae493fc3689...`，16 篇 2025-2026 世界模型评估器官方 `.tar.gz` 零幻觉审计 + 6 项法医大考全绿 `8.00` 页 `0 Warning` `22/22 PASS`）。 |
| **Wave 2 主力（冲刺中）** | **ICML 2027 Main Track** | 摘要 2027-01-14 / 全文 2027-01-22 | **🔒 SAC 终审绿灯封版（Main Track #3 · `SEALED_VAULT #5`，SHA-256 `4b0dcada6d16...`，7.85p 0 Warning）**：**`W2-07`（`RL-ANATOMY / Single-GPU T-Table Flow-RL`）**——Pillar 1–3（5 基准 16 套 3B+ 谱审计 + `P90/P91` 3,800 局跨架构双向双分离 `+48.0 pp, p=3.46×10⁻⁸` + `P92A` 1,400 局 `0.0157%` T-Table 同构与 91.5% 径向幻象/正交核解剖 = **5,200 局严格 FP32**）及手稿前三支柱已过 SAC 逐数字盲审；Pillar 4 单卡 L40S 在线 `P92B v3` 已达阶段盲测 **`ttable_rl_568k@it45` 终盲测达 `MT50 61.0% (+19.0 pp vs it0 42.0%) / OOD20 45.0% (+35.0 pp, 4.5×)`（`2.17 MB` 适配器零主干漂移）**，正跑等参量 `Attn+MLP LoRA (590K)` 对照；同期 0-GPU Position 候选 **`BENCH-04` (`WM-EvalCard`)** 已通过 SAC 6 项法医大考晋升第 4 篇 **`L5`** 封版（Position `2/2` 圆满封箱）；`W2-08 (P98)`、`CA-01 (P99/100)`、`W2-10 (修 1P0+2P1 后排 P101)` 列 `L1_STAGED` 待机。 |
| **Wave 2 待机队列** | **ICML / CoRL 2027** | 顺序锁排队 | **🟠 `L1_STAGED` 已过审码待机（尚未跑卡，严禁预设胜绩）**：**`W2-08`（`TIME-ARROW`：零样本 VLM 机器人奖励奇偶时间反演正交分解）** 已获 SAC `0-Defect PASS` 审码与本地 0-GPU `U1–U6` 单元测试绿灯，严格等待 `P95 (W2-07 P92B-v3)` 全量收官后以 `--priority 98` 上卡。 |
| **已止损清盘线** | — | 已冻结停卡 | **⛔ Wave 2 六项极速止损 / 前置否决**：`W2-01 ASYM-CAM-KV (P86, FALS-22)`、`W2-02 DS-FG (P87, FALS-23)`、`W2-03 EXFLOW (P85, FALS-21)`、`W2-04 Action-Doppler (P88, FALS-24)`、`W2-05 FLOW-CASCADE (0-GPU Veto-1 前置弃用)`、`W2-06 SEC (P94, FALS-25)`；叠加 Wave 1 22 项止损/冻结项（含 `VLA-03 P82 v2 FALS-20` 与 `FRONTIER-01/02/03`），全仓共 **28 项 `L0`** 诚实止损沉底。 |

---

## 二、Wave 1 核心六线与 Wave 2 活跃线全景战绩台账（对齐 SAC v3.0 口径）

| 方向 | 归档与论文资产 | 监控 HTML（`Report-Transit`） | 最新核实硬实测战绩 | 最终定级（SAC 口径） | 实际算力与经费 |
|---|---|---|---|---|---|
| **Idea ⑥ `One Step Is Better Than Ten`**<br>流匹配 VLA 少步 Tweedie 期望与高维壳层几何 | [`main.pdf`](../ideas/idea06_flow_tts/manuscript_icml2027/main.pdf) *(只读封版 `5dcf711`)*<br>[`results/`](../ideas/idea06_flow_tts/results/) | `autoresearch-idea06-onestep-flow-vla-2026-12-10.html` | • **720 对双基座 3-Seed (`seeds={7,42,123}`, FP32)**：`K2_zero 86.94% (626/720, +6.39 pp vs K10 80.56%, p=1.64×10⁻⁵, 80-task CI [+2.78, +10.14] pp)`；`SmolVLA K2_zero 77.50%` vs `K1_zero 71.11% (+6.39 pp)`；`π0.5 K2_zero 96.39% (347/360)` 实现 `5×` 步数压缩。<br>• 官方 `icml2026.sty` 7.0 页正文 PDF 通过 SAC 终审锁版（4 P0 + 5 P1 + 3 P2 全清）。 | **🔒 L5 · ICML 2027 Main SAC 终审绿灯封版 (#1)** | 实耗 `14.5h L40S + 9h Colab L4` ≈ **¥60.3**（0 用 4090） |
| **Idea ② `Ada-RTC / Flow-Stitch`**<br>零反传/1-VJP 异步流分块 | [`main.pdf`](../ideas/idea02_adartc/manuscript_icml2027_official/main.pdf) *(只读封版 `77d7f31`)*<br>[`results_p71_audit/`](../ideas/idea02_adartc/results_p71_audit/) | `autoresearch-idea02-ada-rtc-2026-12-08.html` | • **全面替换为 L40S FP32 公平 `Online-d PI-RTC` `starv=0` 全 4/4 套件等权 `n=240` (2,010 局)**（已废弃旧版 `Static-d` / `n=280` 口径）：<br>• **真实物理 20 Hz**：Ours **`72.1%`** vs Fair `Online-d PI-RTC 30.8% (+41.3 pp, p=1.08×10⁻²², CI [+33.3, +49.2])`、vs `Vanilla 62.1% (+10.0 pp, p=3.16×10⁻³)`。<br>• **模拟 10 Hz**：Ours **`79.2%`** vs Fair `Online-d PI-RTC 60.4% (+18.8 pp, p=3.74×10⁻⁸)`、vs `Vanilla 72.1% (+7.1 pp, p=0.024)`。<br>• 官方 `icml2026.sty` 7.5 页正文 PDF 通过 SAC 终审锁版（0 P0 / 0 P1）。 | **🔒 L5 · ICML 2027 Main SAC 终审绿灯封版 (#3)** | 总计约 **~¥20**（含 P71/P75/P76 公平重跑验真） |
| **Wave 2 `W2-07 RL-ANATOMY / T-Table Flow-RL`**<br>`adaRMS` 0.0156% 时间调制相变与单卡 FP32 在线 RL | `experiments/w207_rl_anatomy/` *(在训活跃目录)* | — | • **Pillar 1–3 共 5,200 局严格 FP32 闭环已过 SAC 逐数字盲核**：5 基准 16 套 3B+ 谱审计（`Pi0.5` 有 `adaRMS` 时间层 `95.5%–96.1%` vs `Pi0` 无 `adaRMS` `1.03%`）+ `P90/P91` 3,800 局跨架构双向双分离 (`+48.0 pp, p=3.46×10⁻⁸`) + `P92A` 1,400 局 `0.0157%` T-Table 同构 (`max_diff=9.54×10⁻⁷`, 闭环 `73.0%/70.0%`) 与 91.5% 径向标量幻象（崩至 `14%–17%`）解剖。<br>• **Pillar 4 `P92B v3` 运行中**：`ttable_rl_568k@it15` 阶段盲测达 **`MT50 57.0% (+15.0 pp vs it0 42.0%, p=0.00149) / OOD 30.0% (vs 10.0%)`**，待全量 45 iters 与等参量 `LoRA (590K)` 完赛过审后再评估升级 `L5`。 | **🔒 L5 · ICML 2027 Main #3 SAC 终审绿灯封版 (#5)** | 已耗 ~¥25 + `P95` 在跑中 |
| **Wave 2 `W2-08 TIME-ARROW`**<br>零样本 VLM 机器人奖励奇偶时间反演正交分解 | `experiments/w208_time_arrow/` *(审码待机目录)* | — | • 已完成 `TOPReward` 官方源码审计、13 路钢人对照矩阵设计、SAC `0-Defect PASS` 复审与本地 0-GPU `U1–U6` 单元测试；严格遵循顺序锁，尚未上卡实测（零提前宣称）。 | **🟠 L1_STAGED · 已过审码待机未验** | ¥0（待 `P95` 完赛后以 `--priority 98` 上卡） |
| **Idea ③ `TV-SCP` / ⑤ `PIT` / ④ `VTTA` / ① `Ada-VFG`** | 各目录 `SUMMARY.md`（均已补 SAC 止损顶帽） | 历史归档 | • `VLA-03 (P82 v2, FALS-20)` 扰动集 `+2.0 pp (p=1.000)` / 干净集 `-4.0 pp`；`VLA-05` 仅弱基座受扰；`VLA-04 (FALS-01/03)` 双边界反跌 `-20.8/-32.2 pp`；`VLA-01 (FALS-02)` 零支撑天花板。 | **⛔ L0 · 诚实证伪止损** | 已结清，停止后续投入 |

---

## 三、同期并行探索线与 Wave 2 极速止损全景收口记录

- **🔒 ICML 2027 Position Track 绿灯封版**：`BENCH-01 Position`（`commit 7a67d0a`，0-GPU 8 套官方源码审计）；DAFC 低摩擦探针方法线已在 `P69 (N=20)` 实测证伪剥离。
- **🟡 熔断暂停 / 静态储备（`L2/L1=11` 含 `W2-08` 待机）**：`VAL-01`（`P72 Can` 真 RGB 外力 `+0.84 pp / EEF40N -10 pp` 熔断暂停，已砍除 `DRG` 选模线）、`RUA-03`（待修基线键名）、`REF-01/03/04/05/07/08/09/10`、`W2-08`（`L1_STAGED` 待机）。
- **⛔ Wave 2 极速止损 / 前置否决（6 项）**：
  - `W2-06 (SEC, P94, FALS-25)`：19.6m Gate A2 早停——`ours_sec 66.67%` 与零特权实时 EMA 标量慢放 `66.67%` 呈 `0W/0L (p=1.000)`，落后高频 `h=3 83.33%`（Veto 1）；
  - `W2-05 (FLOW-CASCADE)`：0-GPU 立项速审因静态 LIBERO 易被单模型长块 `LazyReplan` 击穿，采纳 SAC 建议前置 Veto-1 弃用（¥0 浪费）；
  - `W2-04 (Action-Doppler v2, P88, FALS-24)`：4m Gate A 熔断——相邻动作块有限差分 `cos=0.1022 < 0.50`（Veto 5）；
  - `W2-03 (EXFLOW, P85, FALS-21)`：1 行正则删 `not` 拿 `86.67%` 触发秒停（Veto 1）；
  - `W2-02 (DS-FG, P87, FALS-23)`：位置记忆在第三视角布局不在盲眼分支，盲减反致 `s01_shift -40.00 pp (p=0.001831)`（Veto 4）；
  - `W2-01 (ASYM-CAM-KV, P86, FALS-22)`：28m 熔断——`SlowBase-FastWrist K=8` 闭环从 `91.67%` 暴跌至 `12.50% (-79.17 pp, p=3.81e-6)`（Veto 4）。
- **⛔ Wave 1 诚实证伪 / 无效实验冻结（22 项）**：`VLA-03 (FALS-20)`、`FRONTIER-03 (FALS-19)`、`FRONTIER-02 (FALS-18)`、`FRONTIER-01 (FALS-13)`、`RUA-01/02 (FALS-11/12)`、`WILD-01~09 (FALS-06/07/08/16)`、`VAL-02 (FALS-14)`、`BENCH-02 (FALS-09)`、`VLA-01/04/05 (FALS-01~03)`、`REF-02/06`（全量详见 [`docs/FALSIFICATION_LESSONS.md`](FALSIFICATION_LESSONS.md) 与 [`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md)）。
