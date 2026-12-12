# Auto-Research 全量 Idea 分类总览与审核索引（7 大方向 × 56 条目 · SAC v3.1 零黑户纳管版）

> **更新时间**：2026-12-13 05:02 CST  
> **唯一事实源**：[`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)（与 [`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md)、[`dashboard/idea_tags.json`](../dashboard/idea_tags.json) 及桌面看板 `http://127.0.0.1:8768` 全量 56 条 100% 同步；已通过 `scripts/lint_repo_hygiene.py v2` 零黑户目录校验）。  
> **全仓最新结构**：总计 **56 条** ＝ **`L5` 终审绿灯封版 3 篇** ｜ **`L4` 双线冲刺 2 项（`W2-07` GPU 主力 + `BENCH-04` 0-GPU Position，均严禁提前标 `L5`）** ｜ **`L3` 待返工 0 项** ｜ **`L2/L1` 储备与待机 15 项（含 `L1_STAGED W2-08 / CA-01 / W2-10` 与 `L1_RESERVE CA-02 / BD-03`）** ｜ **`⛔ L0` 止损/拦截冻结 36 项**。  
> **只读封版保护区（唯一 3 篇 SAC 终审绿灯）**：
> 1. **`VLA-06`**（ICML 2027 Main，`commit 5dcf711`，`ideas/idea06_flow_tts/manuscript_icml2027/main.pdf`）
> 2. **`BENCH-01 Position`**（ICML 2027 Position · 0-GPU，`commit 7a67d0a`，`experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`）
> 3. **`VLA-02`**（ICML 2027 Main，`commit 77d7f31`，`ideas/idea02_adartc/manuscript_icml2027_official/main.pdf`）

---

## 一、八道一票否决筛选硬槛（Veto 1–8）与 100 分准入卡（Schema v2.0 / PLAYBOOK v3.1）

结合全仓 36 项证伪/止损复盘（[`docs/FALSIFICATION_LESSONS.md`](FALSIFICATION_LESSONS.md) `FALS-01` ~ `FALS-28` + 0-GPU 前置否决 `W2-05`）与 [`docs/PLAYBOOK.md §11–13 v3.1`](PLAYBOOK.md)，任何新课题或进入下一阶段的实验触犯以下任意一条，**直接一票否决停卡**：

| 硬槛编号 | 一票否决触发条件 | 典型反例教训 |
|---|---|---|
| **Veto 1｜平凡基准可解与统计覆盖破产否决** | 若存在 **≤ 10 行解析几何、缓存 $z(0)$、固定视角、`stateless`、1 行正则去否定、EKF、单模型 `LazyReplan`、零校准在线均值+Hadamard、平凡硬去重 `Res_Hard_Dedup`、同频 EMA 慢放 + `h=3` 双对照** 即可持平/击败，或漂移下 95% CI 覆盖率欠标 `> 3 pp`，直接否决。 | `BENCH-05/07 (FALS-28)`（2/3 榜单输 `Res_Hard_Dedup`；序贯 PPI 覆盖率崩至 `75.8%/42.4%`）、`W2-09 (FALS-26)`、`BD-01 (FALS-27)`、`W2-06 (FALS-25)`、`W2-05`、`W2-03`、`RUA-02`、`FRONTIER-01/02` |
| **Veto 2｜强基座原生免疫与零效应否决** | 若在 **3B+ 强基座上原生免疫**，或大规模实测主现象接近零效应/不显著，直接否决。 | `BENCH-06 (FALS-28)`（29,760 rollouts 平局仅 `1.44%`, AUROC 差 `2.5e-5`）、`CA-03 (FALS-27)`、`VLA-04/05`、`BENCH-02`、`FRONTIER-03` |
| **Veto 3｜无零特权公开 3D 路径或文献严重撞车否决** | 若无法在 **100% 零特权（禁偷喂专家预热/改题硬编码）** 下挂载公开 3D 强基准（MetaWorld-MT50 / ManiSkill3 / CALVIN / RoboTwin / RoboMimic / SimplerEnv / RLBench / LIBERO；**⛔ 新任务禁用 `RoboDojo`，历史已封存结果除外**），或与近期文献大面积直接撞车，直接否决。 | `BENCH-03 (FALS-28)`（与 12 篇新文撞车 0-GPU 止损）、`BD-02 (FALS-27)`（L667 双标偷喂 150 条专家演示）、`WILD-02/04/05/06` |
| **Veto 4｜闭环净增益不足否决** | 若对不折腾公平 `Vanilla` 基线的**公开 3D 闭环净增益 < +7 pp（或统计不显著）且无 ≥ 1.5× 无损加速**，直接否决止损。 | `W2-01 (FALS-22)`、`W2-02 (FALS-23)`、`VLA-03 (FALS-20)`、`VAL-01`、`VAL-02` |
| **Veto 5｜开环代理指标脱钩否决** | 严禁仅凭开环误差、帧间相对漂移、相邻动作块数值微分、离流形 MSE、或离散置信度边际等**代理指标**替代真实 3D 闭环成功率（`SR`）判 GO 或扩表。 | `W2-04 (Action-Doppler / FALS-24)`（4m 熔断）、`WILD-09`、`FRONTIER-02` |
| **Veto 6｜伪具身跨学科移植否决** | 严禁把纯文本 LLM / KV Cache / 纯图像推理系统技巧贴上“具身/VLA”标签，而无真实物理接触/闭环控制动力学耦合。 | `WILD-01`、`WILD-08` |
| **Veto 7｜代数恒等、挑题偏置与长度截断否决** | 严禁把对称/反对称代数恒等式计入主胜绩、严禁从历史日志事后挑题在同 `trial` 复测（`Double-Dipping`）、严禁把时长敏感轨迹预压成同一固定帧数破坏时间信号。 | `CA-03 (FALS-27)`（L73 事后挑 7 题同 trial 复测拦截）、`W2-08 (TIME-ARROW)`（隔离 `algebraic_invariants_audit`） |
| **Veto 8｜同轨同模板拆篇饱和与安全护盾过冻结否决** | 同届顶会 **Position Track 全仓硬配额 $\le 2$ 篇**（禁止同模板 `*-Card` 批量拆篇），且安全护盾冻结率 `> 50%` 或跨 seed 方差失控直接否决/封存。 | `BD-03 (Conformal Safety)`（7-DoF Panda `safe_sr 24.44%±33.01%` 且 `75.56%` 步数冻结，叠加 Position 已有 `BENCH-01 + BENCH-04` 2/2 满额，封存 `L1_RESERVE`） |

### 100 分准入卡（通过 Veto 1–8 后按总分排上卡优先级，≥ 75 分准入）

| 评估维度 | 满分 | 评分标准 |
|---|---:|---|
| **1. 反直觉机理与 AI 审稿高分度** | 25 | 打脸社区默认共识 + 1 条简洁数学/物理机理分解，非稀碎边角料 |
| **2. 强基座公开 3D 闭环可证伪速度** | 25 | 首小时内即可在公开 3D 基准 + `≥3B` 强基座（如 `π0.5`）出零特权配对 CRN 铁证 |
| **3. 抗平凡基准与方法简洁度** | 20 | 显著胜过 `Vanilla` + 平凡上界，核心干预 ≤ 15 行无 hack，零黑户目录 |
| **4. 范式赛道胜率与撞车安全垫** | 15 | 落在高成活率范式（`T1/T2/T3`），不超 Position 硬配额，2026 arXiv 3 轮查新无撞车 |
| **5. 算力 ROI 与审稿抗打死度** | 15 | 单张 L40S/Colab 可收齐 3-Seed + Holm/Bootstrap 主表，统计覆盖率与人类审稿无硬伤 |

### 四维正交分类 Schema v2.0（同步落盘于 [`dashboard/idea_tags.json`](../dashboard/idea_tags.json)）

| 正交维度 | 字段名 | 枚举值与当前 56 题分布 |
|---|---|---|
| **维度 1 · 研究大类** | `primary` + `risk_zone` | 🟢 Proven 板块：🌀噪声(1/17)、⚡性能(1/9)、🛡️评测/安全(1/11)；🔴 0%-Survival 高危板块：👁️视觉(0/8)、🤏接触(0/6)、🧠记忆(0/1)、🤖RUA代理(0/4) |
| **维度 2 · 方法范式** | `paradigm_type` | `T1_THEORY_ZERO_TRAIN`（含 `VLA-06`、`W2-07`、`W2-08`、`CA-01`、`W2-10`）、`T2_SYSTEM_WALLCLOCK_LAW`（含 `VLA-02`）、`T3_FORENSIC_POSITION`（含 `BENCH-01`、`BENCH-04`）、`T4_WRAPPER_RETRAIN_OR_AGENT` |
| **维度 3 · 证据层级** | `evidence_tier` | `L5`（3 篇封版） / `L4`（2 项冲刺：`W2-07`、`BENCH-04`） / `L3`（0） / `L2`（2） / `L1`（13，含 `L1_STAGED W2-08/CA-01/W2-10` 与 `L1_RESERVE CA-02/BD-03`） / `L0`（36 项止损拦截） |
| **维度 4 · 死因归因码** | `failure_code` | `NONE_SEALED` (3) / `ACTIVE_L4_VERIFYING` (2) / `PAUSED_VETO4` (2) / `UNVERIFIED_RESERVE` (13) / `VETO1_TRIVIAL_BEATEN` (12) / `VETO2_STRONG_BACKBONE_IMMUNE` (7) / `VETO3_TOY_OR_PRIVILEGE` (5) / `VETO4_NO_VANILLA_GAIN` (6) / `VETO5_PROXY_DECOUPLED` (2) / `VETO6_FAKE_EMBODIED` (2) / `RED_OCEAN` (2) |

---

## 二、7 大研究方向真实成活率表（全量 56 条统计）

| 大类标签 | 主归属条目数 | 🔒 L5 绿灯封版 | 成活率 (`L5 / 总数`) | 🔥 L4 冲刺主力 | ⚠️ L3 待返工 | 🟡 L2 / 🟠 L1 储备与待机 | ⛔ L0 止损/拦截冻结 | 当前板块结论 |
|---|---:|---|---:|---|---:|---|---|---|
| **🌀 噪声与流场** | **17** | **1** (`VLA-06`) | **5.9% (`1/17`)** | **1** (`W2-07`) | 0 | **6** (`VAL-01`, `REF-01`, `REF-03`, `REF-08`, `REF-10`, `W2-10`) | **9** (`VAL-02`, `FRONTIER-03`, `WILD-09`, `REF-02`, `W2-02`, `W2-03`, `CA-03`, `BD-01`, `BD-02`) | `VLA-06` 封版；`W2-07` 为 GPU `L4` 主力（`ttable@it45 61%/OOD 45%`）；`W2-10 (GHOST-FLOW)` `L1_STAGED` 待修过审；止损 `W2-02/03, CA-03, BD-01/02` |
| **⚡ 性能与系统** | **9** | **1** (`VLA-02`) | **11.1% (`1/9`)** | 0 | 0 | **1** (`CA-02`) | **7** (`WILD-01`, `WILD-02`, `WILD-08`, `W2-01`, `W2-04`, `W2-05`, `W2-09`) | `VLA-02` 公平 Online-d `n=240` 封版；`CA-02` 暂缓防拆篇；止损 `W2-01/04` 及 0-GPU 否决 `W2-05/09` |
| **👁️ 视觉与感知** | **8** | 0 | **0.0% (`0/8`)** | 0 | 0 | **1** (`REF-09`) | **7** (`VLA-01`, `VLA-04`, `VLA-05`, `BENCH-02`, `FRONTIER-02`, `WILD-05`, `WILD-07`) | **全仓最高雷区**：7/8 已止损（含 `FRONTIER-02 P80` 自证伪），仅余静态储备 `REF-09` |
| **🤏 接触与控制** | **6** | 0 | **0.0% (`0/6`)** | 0 | 0 | **3** (`REF-04`, `REF-05`, `REF-07`) | **3** (`WILD-03`, `WILD-04`, `W2-06`) | `WILD-03/04` 与 `W2-06 (SEC P94)` 均已止损，仅余参考储备 |
| **🛡️ 安全与评测** | **11** | **1** (`BENCH-01`) | **9.1% (`1/11`)** | **1** (`BENCH-04`) | 0 | **3** (`W2-08`, `CA-01`, `BD-03`) | **6** (`VLA-03`, `REF-06`, `BENCH-03`, `BENCH-05`, `BENCH-06`, `BENCH-07`) | `BENCH-01 Position` 封版 + `BENCH-04` `L4` Position 冲刺（2/2 满额触发 `Veto 8` 封存 `BD-03`）；`W2-08/CA-01` 审码待机；四连止损 `BENCH-03/05/06/07 (FALS-28)` |
| **🧠 记忆与长程** | **1** | 0 | **0.0% (`0/1`)** | 0 | 0 | 0 | **1** (`WILD-06`) | `WILD-06` 硬编码改题特权已冻结 |
| **🤖 代码代理 RUA** | **4** | 0 | **0.0% (`0/4`)** | 0 | 0 | **1** (`RUA-03`) | **3** (`RUA-02`, `RUA-01`, `FRONTIER-01`) | `RUA-01/02` 与 `FRONTIER-01` 均已诚实止损，仅余 `RUA-03` 储备 |
| **全仓合计** | **56** | **3** | **5.4% (`3/56`)** | **2** (`W2-07`, `BENCH-04`) | **0** | **15** | **36** | **3 篇 L5 封版 + 2 项 L4 冲刺 + 3 项 L1_STAGED + 零黑户目录 v3.1 守卫** |

---

## 三、SAC 终审五层处置清单（严禁过分自信措辞）

1. **🔒 L5 · SAC 终审绿灯封版（只读冻结保护区，共 3 篇）**：`VLA-06`（`5dcf711`）、`BENCH-01 Position`（`7a67d0a`）、`VLA-02`（`77d7f31`）。
2. **🔥 L4 · 双线冲刺主力（2 项，严禁提前标 `L5`）**：① **`W2-07`**（`RL-ANATOMY / T-Table Flow-RL`，GPU 主力，`P92B-v3 ttable@it45 61.0% / OOD 45.0%`，正跑 `LoRA` 对照）；② **`BENCH-04`**（`WM-EvalCard` 0-GPU Position 稿审，待清 SAC `2 P0 + 1 P1` 后复审）。
3. **⚠️ L3 · 待返工整改（0 项，悬案归零）**。
4. **🟡 L2 / 🟠 L1 · 审码待机、暂缓与静态储备（15 项）**：`L1_STAGED` 待机 **`W2-08 (P98)`**、**`CA-01 (P99/P100)`**、**`W2-10 (修 1 P0+2 P1 后排 P101)`**；`L1_RESERVE` 封存 **`CA-02`** 与 **`BD-03 (Veto 8)`**；其余 `VAL-01`（`L2`）、`RUA-03`（`L2`）、`REF-01/03/04/05/07/08/09/10`。
5. **⛔ L0 · 已止损 / 审码拦截冻结（强制沉底标红，共 36 项，覆盖 `FALS-01 ~ FALS-28`）**：`VLA-03`、`VLA-01`、`VLA-04`、`VLA-05`、`VAL-02`、`BENCH-02`、`RUA-02`、`RUA-01`、`FRONTIER-01`、`FRONTIER-02`、`FRONTIER-03`、`WILD-01`、`WILD-02`、`WILD-03`、`WILD-04`、`WILD-05`、`WILD-06`、`WILD-07`、`WILD-08`、`WILD-09`、`REF-02`、`REF-06`、`W2-01`、`W2-02`、`W2-03`、`W2-04`、`W2-05`、`W2-06`、`W2-09`、`CA-03`、`BD-01`、`BD-02`、`BENCH-03`、`BENCH-05`、`BENCH-06`、`BENCH-07`。

> 完整 56 条逐项核实指标、SAC 审计要点与处置方案见唯一事实源：[`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md) 与 [`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)。
