# Auto-Research 全量 Idea 分类总览与审核索引（7 大方向 × 44 条目 · SAC v3.0 连号对齐版）

> **更新时间**：2026-12-13 03:26 CST  
> **唯一事实源**：[`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)（与 [`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md)、[`dashboard/idea_tags.json`](../dashboard/idea_tags.json) 及桌面看板 `http://127.0.0.1:8768` 全量 44 条 100% 同步；已通过 `scripts/lint_repo_hygiene.py` 自动化校验）。  
> **全仓最新结构**：总计 **44 条** ＝ **`L5` 终审绿灯封版 3 篇** ｜ **`L4` 唯一高优在训主力 1 项（`W2-07`，严禁提前标 `L5`）** ｜ **`L3` 待返工 0 项** ｜ **`L2/L1` 储备与待机 11 项（含 `L1_STAGED` 待机未验 `W2-08`）** ｜ **`⛔ L0` 止损/无效冻结 29 项**。  
> **只读封版保护区（唯一 3 篇 SAC 终审绿灯）**：
> 1. **`VLA-06`**（ICML 2027 Main，`commit 5dcf711`，`ideas/idea06_flow_tts/manuscript_icml2027/main.pdf`）
> 2. **`BENCH-01 Position`**（ICML 2027 Position · 0-GPU，`commit 7a67d0a`，`experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`）
> 3. **`VLA-02`**（ICML 2027 Main，`commit 77d7f31`，`ideas/idea02_adartc/manuscript_icml2027_official/main.pdf`）

---

## 一、七道一票否决筛选硬槛（Veto 1–7）与 100 分准入卡（Schema v2.0 / PLAYBOOK v3.0）

结合全仓 29 项证伪/止损复盘（[`docs/FALSIFICATION_LESSONS.md`](FALSIFICATION_LESSONS.md) `FALS-01` ~ `FALS-26` + 0-GPU 前置否决 `W2-05`）与 [`docs/PLAYBOOK.md §11–13 v3.0`](PLAYBOOK.md)，任何新课题或进入下一阶段的实验触犯以下任意一条，**直接一票否决停卡**：

| 硬槛编号 | 一票否决触发条件 | 典型反例教训 |
|---|---|---|
| **Veto 1｜平凡基准可解否决** | 若存在 **≤ 10 行解析几何、直接缓存初始帧 $z(0)$、固定正交双视角、无历史 `stateless`、1 行正则去否定、经典 EKF、单模型长块 `LazyReplan`、零校准在线均值+Hadamard，或同频零特权在线标量 EMA 慢放 + 高频重规划 `h=3` 双对照** 即可持平或击败己方方案，直接否决。 | `W2-09 (HOMO-RMS / FALS-26)`（**0 秒 GPU / 123.9s 纯 CPU 验尸标杆**：零校准在线均值+Hadamard `rel_L2=8.83%` 击败 1-Noise 校准 `9.96%`）、`W2-06 (SEC / FALS-25)`（EMA 慢放 `66.67%` 持平且均输 `h=3 83.33%`）、`W2-05`、`W2-03`、`RUA-02`、`FRONTIER-02`、`FRONTIER-01`、`WILD-07` |
| **Veto 2｜强基座原生免疫否决** | 若在 **3B+ 强预训练基座（如 `π0.5`）上原生成功率已 > 90% 或原生免疫**（仅在弱基座/小模型上看到假阳性涨点），直接否决。 | `VLA-04`（`π0.5` 反跌 `-20.83 pp`）、`VLA-05`、`BENCH-02`、`FRONTIER-03`（`π0.5 PPO` 反升 `+6.67 pp`）、`WILD-08-SEKA` |
| **Veto 3｜无零特权公开 3D 路径否决** | 若无法在 **100% 零特权（禁 `xpos`/真值分割/隐藏噪声参数/改题硬编码）** 条件下首小时直接挂载公开 3D 具身基准（MetaWorld-MT50 / ManiSkill3 / CALVIN / RoboTwin / RoboMimic / SimplerEnv / RLBench / LIBERO；**⛔ 新任务禁用 `RoboDojo`，历史已封存结果除外**）验证，直接否决。 | `WILD-02/04/05/06`（0 JSON 玩具、零重力浮块偷喂槽位、硬编码 `arch=='workspace_ram'` 改题） |
| **Veto 4｜闭环净增益不足否决** | 若对不折腾公平 `Vanilla` 基线的**公开 3D 闭环净增益 < +7 pp（或统计不显著）且无 ≥ 1.5× 无损加速**，直接否决止损。 | `W2-01 (ASYM-CAM-KV / FALS-22)`（冻结第三视角 KV 暴跌 `-79.17 pp`）、`W2-02 (DS-FG / FALS-23)`（盲眼减法致 `s01_shift -40.00 pp`）、`VLA-03`（`P82 v2` `+2.0 pp, p=1.000`）、`VAL-01`（`P72` `+0.84 pp` 熔断）、`VAL-02` |
| **Veto 5｜开环代理指标脱钩否决** | 严禁仅凭开环误差、帧间相对漂移、相邻动作块数值微分、离流形 MSE、或离散置信度边际等**代理指标**替代真实 3D 闭环成功率（`SR`）判 GO 或扩表。 | `W2-04 (Action-Doppler / FALS-24)`（相邻动作块有限差分 `cos=0.1022` 噪声淹没，4m 熔断）、`WILD-09`、`FRONTIER-02` |
| **Veto 6｜伪具身跨学科移植否决** | 严禁把纯文本 LLM / KV Cache / 纯图像推理系统技巧贴上“具身/VLA”标签，而无真实物理接触/闭环控制动力学耦合。 | `WILD-01`（24 道纯文本整数加法冒充 VLA 精度）、`WILD-08`（纯 NIAH 文本探针 + 开 QFetch 后选层 0 增量） |
| **Veto 7｜代数恒等与长度/截断偏置否决** | 严禁把对称/反对称构造的代数恒等式（如 $t=T$ 终点恒反对称、静止恒零）计入实验主胜绩，或把时长敏感的快成功/慢超时轨迹预压成同一固定帧数破坏时间信号。 | `W2-08 (TIME-ARROW)` 预注册防线：将 $t=T$ 与静止恒零严格隔离至 `algebraic_invariants_audit`，仅以中间前缀倒放 VOC、未归一化 AUROC 与真实 3D 闭环 Best-of-4 裁决 |

### 100 分准入卡（通过 Veto 1–7 后按总分排上卡优先级，≥ 75 分准入）

| 评估维度 | 满分 | 评分标准 |
|---|---:|---|
| **1. 反直觉机理与 AI 审稿高分度** | 25 | 打脸社区默认共识 + 1 条简洁数学/物理机理分解，非稀碎边角料 |
| **2. 强基座公开 3D 闭环可证伪速度** | 25 | 首小时内即可在公开 3D 基准 + `≥3B` 强基座（如 `π0.5`）出零特权配对 CRN 铁证 |
| **3. 抗平凡基准与方法简洁度** | 20 | 显著胜过 `Vanilla` + 0-LLM/缓存/EMA 慢放/高频 `h=3`/在线均值/EKF 平凡上界，核心干预 ≤ 15 行无 hack |
| **4. 范式赛道胜率与撞车安全垫** | 15 | 落在高成活率范式（`T1/T2/T3`），2026 arXiv 3 轮查新无直接撞车 |
| **5. 算力 ROI 与审稿抗打死度** | 15 | 单张 L40S/Colab 可收齐 3-Seed + Holm/Bootstrap 主表，人类审稿无硬伤可抓 |

### 四维正交分类 Schema v2.0（同步落盘于 [`dashboard/idea_tags.json`](../dashboard/idea_tags.json)）

| 正交维度 | 字段名 | 枚举值与当前 44 题分布 |
|---|---|---|
| **维度 1 · 研究大类** | `primary` + `risk_zone` | 🟢 Proven 板块：🌀噪声(1/13)、⚡性能(1/8)、🛡️评测/安全(1/4)；🔴 0%-Survival 高危板块：👁️视觉(0/8)、🤏接触(0/6)、🧠记忆(0/1)、🤖RUA代理(0/4) |
| **维度 2 · 方法范式** | `paradigm_type` | `T1_THEORY_ZERO_TRAIN`（含 `VLA-06`、`W2-07`、`W2-08`）、`T2_SYSTEM_WALLCLOCK_LAW`（含 `VLA-02`）、`T3_FORENSIC_POSITION`（含 `BENCH-01`）、`T4_WRAPPER_RETRAIN_OR_AGENT` |
| **维度 3 · 证据层级** | `evidence_tier` | `L5`（3 篇封版） / `L4`（1 项在训：`W2-07`） / `L3`（0） / `L2`（2） / `L1`（9，含 `L1_STAGED W2-08`） / `L0`（29 项止损） |
| **维度 4 · 死因归因码** | `failure_code` | `NONE_SEALED` (3) / `ACTIVE_L4_VERIFYING` (1) / `PAUSED_VETO4` (2) / `UNVERIFIED_RESERVE` (9) / `VETO1_TRIVIAL_BEATEN` (9) / `VETO2_STRONG_BACKBONE_IMMUNE` (5) / `VETO3_TOY_OR_PRIVILEGE` (4) / `VETO4_NO_VANILLA_GAIN` (6) / `VETO5_PROXY_DECOUPLED` (2) / `VETO6_FAKE_EMBODIED` (2) / `RED_OCEAN` (1) |

---

## 二、7 大研究方向真实成活率表（全量 44 条统计）

| 大类标签 | 主归属条目数 | 🔒 L5 绿灯封版 | 成活率 (`L5 / 总数`) | 🔥 L4 在训主力 | ⚠️ L3 待返工 | 🟡 L2 / 🟠 L1 储备与待机 | ⛔ L0 止损/无效冻结 | 当前板块结论 |
|---|---:|---|---:|---|---:|---|---|---|
| **🌀 噪声与流场** | **13** | **1** (`VLA-06`) | **7.7% (`1/13`)** | **1** (`W2-07`) | 0 | **5** (`VAL-01`, `REF-01`, `REF-03`, `REF-08`, `REF-10`) | **6** (`VAL-02`, `FRONTIER-03`, `WILD-09`, `REF-02`, `W2-02`, `W2-03`) | `VLA-06` 封版；`W2-07` 为唯一 `L4` 在训主力（Pillar 1–3 5,200 局盲审通过 + `P92B-v3 it=15 MT50 57.0%`）；Wave 2 极速止损 `W2-02/W2-03` |
| **⚡ 性能与系统** | **8** | **1** (`VLA-02`) | **12.5% (`1/8`)** | 0 | 0 | 0 | **7** (`WILD-01`, `WILD-02`, `WILD-08`, `W2-01`, `W2-04`, `W2-05`, `W2-09`) | `VLA-02` 公平 Online-d `n=240` 封版；Wave 2 极速止损 `W2-01`（28m）、`W2-04`（4m）及 0-GPU 前置否决 `W2-05` / `W2-09 (FALS-26 标杆)` |
| **👁️ 视觉与感知** | **8** | 0 | **0.0% (`0/8`)** | 0 | 0 | **1** (`REF-09`) | **7** (`VLA-01`, `VLA-04`, `VLA-05`, `BENCH-02`, `FRONTIER-02`, `WILD-05`, `WILD-07`) | **全仓最高雷区**：7/8 已止损（含 `FRONTIER-02 P80` 自证伪），仅余静态储备 `REF-09` |
| **🤏 接触与控制** | **6** | 0 | **0.0% (`0/6`)** | 0 | 0 | **3** (`REF-04`, `REF-05`, `REF-07`) | **3** (`WILD-03`, `WILD-04`, `W2-06`) | `WILD-03/04` 与 `W2-06 (SEC P94)` 均已止损，仅余参考储备 |
| **🛡️ 安全与评测** | **4** | **1** (`BENCH-01`) | **25.0% (`1/4`)** | 0 | 0 | **1** (`W2-08`) | **2** (`VLA-03`, `REF-06`) | `BENCH-01 Position` 0-GPU 封版；`W2-08 (TIME-ARROW)` 已过 SAC 审码列 `L1_STAGED` 待机未验；`VLA-03 (P82 v2)` 证伪止损 |
| **🧠 记忆与长程** | **1** | 0 | **0.0% (`0/1`)** | 0 | 0 | 0 | **1** (`WILD-06`) | `WILD-06` 硬编码改题特权已冻结 |
| **🤖 代码代理 RUA** | **4** | 0 | **0.0% (`0/4`)** | 0 | 0 | **1** (`RUA-03`) | **3** (`RUA-02`, `RUA-01`, `FRONTIER-01`) | `RUA-01/02` 与 `FRONTIER-01` 均已诚实止损，仅余 `RUA-03` 储备 |
| **全仓合计** | **44** | **3** | **6.8% (`3/44`)** | **1** (`W2-07`) | **0** | **11** | **29** | **3 篇 L5 封版 + 1 项 L4 (`W2-07`) 冲刺 + 1 项 L1_STAGED (`W2-08`) 待机 + Veto 1–7 护航** |

---

## 三、SAC 终审五层处置清单（严禁过分自信措辞）

1. **🔒 L5 · SAC 终审绿灯封版（只读冻结保护区，共 3 篇）**：
   - `VLA-06`（Main，`5dcf711`）
   - `BENCH-01 Position`（Position · 0-GPU，`7a67d0a`；已移除不显著 `n=10 OLS w_Prec` 与已证伪 DAFC 探针线）
   - `VLA-02`（Main，`77d7f31`；已全面替换为公平 `Online-d PI-RTC` `starv=0` 等权 `n=240` 指标）
2. **🔥 L4 · 唯一高优 GPU 在训主力（1 项，严禁提前标 `L5`）**：
   - **`W2-07`（`RL-ANATOMY / T-Table Flow-RL`）**：Pillar 1–3（5,200 局严格 FP32 闭环）及手稿前三支柱已通过 SAC 逐数字盲审；Pillar 4 单卡 L40S 在线 `P92B-v3` 阶段盲测已达 `it=15 MT50 57.0% (+15.0 pp, p=0.00149) / OOD 30.0%`，待全量完赛过审后方可评估升级 `L5`。
3. **⚠️ L3 · 待返工整改（0 项，悬案归零）**：
   - 原唯一 `L3` 项 `VLA-03` 已于 `P82 v2` 证伪并移入 `⛔ L0`（`FALS-20`）。
4. **🟡 L2 / 🟠 L1 · 熔断暂停、静态储备与审码待机（11 项）**：
   - **`W2-08`（`TIME-ARROW`, `L1_STAGED`）**：已获 SAC `0-Defect PASS` 审码与本地 0-GPU 单测绿灯，顺序锁等待 `P95` 完赛后以 `--priority 98` 上卡（尚未跑卡，零提前胜绩宣称）；
   - `VAL-01`（`P72` 真 RGB 外力 `+0.84 pp` 熔断暂停，已砍除 `DRG` 选模线）、`RUA-03`（待修基线键名）、`REF-01/03/04/05/07/08/09/10`。
5. **⛔ L0 · 已止损 / 无效实验冻结（强制沉底标红，共 29 项，覆盖 `FALS-01 ~ FALS-26` + `W2-05`）**：
   - `VLA-03`、`VLA-01`、`VLA-04`、`VLA-05`、`VAL-02`、`BENCH-02`、`RUA-02`、`RUA-01`、`FRONTIER-01`、`FRONTIER-02`、`FRONTIER-03`、`WILD-01`、`WILD-02`、`WILD-03`、`WILD-04`、`WILD-05`、`WILD-06`、`WILD-07`、`WILD-08`、`WILD-09`、`REF-02`、`REF-06`、`W2-01`、`W2-02`、`W2-03`、`W2-04`、`W2-05`、`W2-06`、`W2-09`。

> 完整 44 条逐项核实指标、SAC 审计要点与处置方案见唯一事实源：[`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md) 与 [`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)。
