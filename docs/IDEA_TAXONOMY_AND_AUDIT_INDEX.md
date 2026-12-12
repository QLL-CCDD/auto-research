# Auto-Research 全量 Idea 分类总览与审核索引（7 大方向 × 35 条目 · SAC 终审对齐版）

> **更新时间**：2026-12-12 07:16 CST  
> **唯一事实源**：[`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)（与 [`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md)、[`dashboard/idea_tags.json`](../dashboard/idea_tags.json) 及桌面看板 `http://127.0.0.1:8768` 全量 35 条 100% 同步；已彻底清除旧版夸大与失真状态）。  
> **终局全仓结构**：总计 **35 条** ＝ **`L5` 终审绿灯封版 3 篇** ｜ **`L4` 高优主攻 0 项** ｜ **`L3` 待返工 0 项（悬案归零）** ｜ **`L2/L1` 静态储备 10 项** ｜ **`⛔ L0` 止损/无效冻结 22 项**。  
> **只读封版保护区（唯一 3 篇 SAC 终审绿灯）**：
> 1. **`VLA-06`**（ICML 2027 Main，`commit 5dcf711`，`ideas/idea06_flow_tts/manuscript_icml2027/main.pdf`）
> 2. **`BENCH-01 Position`**（ICML 2027 Position · 0-GPU，`commit 7a67d0a`，`experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`）
> 3. **`VLA-02`**（ICML 2027 Main，`commit 77d7f31`，`ideas/idea02_adartc/manuscript_icml2027_official/main.pdf`）

---

## 一、六道一票否决筛选硬槛（Veto 1–6）与 100 分准入卡（Schema v2.0）

结合全仓 22 项证伪/止损复盘（[`docs/FALSIFICATION_LESSONS.md`](FALSIFICATION_LESSONS.md) `FALS-01` ~ `FALS-20`）与 [`docs/PLAYBOOK.md §11 v2.0`](PLAYBOOK.md)，任何新课题或进入下一阶段的实验触犯以下任意一条，**直接一票否决停卡**：

| 硬槛编号 | 一票否决触发条件 | 典型反例教训 |
|---|---|---|
| **Veto 1｜平凡基准可解否决** | 若存在 **≤ 10 行解析几何、直接缓存初始帧 $z(0)$、固定正交双视角、无历史 `stateless` 或经典 EKF** 即可持平或击败己方方案，直接否决。 | `RUA-02`（4B `40.7%` / 8B `63.9%` 输 0-LLM 解析正交 `89.8%`）、`FRONTIER-02`（回填 $t=0$ 败给 0ms 缓存 $z(0)$）、`FRONTIER-01`（输 `stateless 36.11%`）、`WILD-07`（强遮挡输 EKF） |
| **Veto 2｜强基座原生免疫否决** | 若在 **3B+ 强预训练基座（如 `π0.5`）上原生成功率已 > 90% 或原生免疫**（仅在弱基座/小模型上看到假阳性涨点），直接否决。 | `VLA-04`（`π0.5` 反跌 `-20.83 pp`）、`VLA-05`（`π0.5` 原生免疫）、`BENCH-02`（`π0.5` 原生 `Overshoot=0%`）、`FRONTIER-03`（`π0.5 PPO` 反升 `+6.67 pp`）、`WILD-08-SEKA` |
| **Veto 3｜无零特权公开 3D 路径否决** | 若无法在 **100% 零特权（禁 `xpos`/真值分割/隐藏噪声参数/改题硬编码）** 条件下首小时直接挂载公开 3D 具身基准（LIBERO / RoboMimic / RoboDojo / ManiSkill3）验证，直接否决。 | `WILD-02/04/05/06`（0 JSON 玩具、零重力浮块偷喂槽位、硬编码 `arch=='workspace_ram'` 改题） |
| **Veto 4｜闭环净增益不足否决** | 若对不折腾公平 `Vanilla` 基线的**公开 3D 闭环净增益 < +7 pp（或统计不显著）且无 ≥ 1.5× 无损加速**，直接否决止损。 | `VLA-03`（`P82 v2` 扰动集 `+2.0 pp, p=1.000`、干净集 `-4.0 pp`）、`VAL-01`（`P72` 真 RGB 外力 `+0.84 pp` 熔断）、`VAL-02`（真 3D SAC 垫底） |
| **Veto 5｜开环代理指标脱钩否决** | 严禁仅凭开环误差、帧间相对漂移、离流形 MSE、或离散置信度边际等**代理指标**替代真实 3D 闭环成功率（`SR`）判 GO 或扩表。 | `WILD-09`（离散边际在自由/接触区完全反转）、`FRONTIER-02`（压低相对帧间漂移至 `4 mm` 但静态绝对深度误差 `289–505 mm`、闭环 `5.56%`） |
| **Veto 6｜伪具身跨学科移植否决** | 严禁把纯文本 LLM / KV Cache / 纯图像推理系统技巧贴上“具身/VLA”标签，而无真实物理接触/闭环控制动力学耦合。 | `WILD-01`（24 道纯文本整数加法冒充 VLA 精度）、`WILD-08`（纯 NIAH 文本探针 + 开 QFetch 后选层 0 增量） |

### 100 分准入卡（通过 Veto 1–6 后按总分排上卡优先级，≥ 75 分准入）

| 评估维度 | 满分 | 评分标准 |
|---|---:|---|
| **1. 反直觉机理与 AI 审稿高分度** | 25 | 打脸社区默认共识 + 1 条简洁数学/物理机理分解，非稀碎边角料 |
| **2. 强基座公开 3D 闭环可证伪速度** | 25 | 首小时内即可在公开 3D 基准 + `≥3B` 强基座（如 `π0.5`）出零特权配对 CRN 铁证 |
| **3. 抗平凡基准与方法简洁度** | 20 | 显著胜过 `Vanilla` + 0-LLM/缓存/EKF 平凡上界，核心干预 ≤ 15 行无 hack |
| **4. 范式赛道胜率与撞车安全垫** | 15 | 落在高成活率范式（`T1/T2/T3`），2026 arXiv 3 轮查新无直接撞车 |
| **5. 算力 ROI 与审稿抗打死度** | 15 | 单张 L40S/Colab 可收齐 3-Seed + Holm/Bootstrap 主表，人类审稿无硬伤可抓 |

### 四维正交分类 Schema v2.0（同步落盘于 [`dashboard/idea_tags.json`](../dashboard/idea_tags.json)）

| 正交维度 | 字段名 | 枚举值与当前 35 题分布 |
|---|---|---|
| **维度 1 · 研究大类** | `primary` + `risk_zone` | 🟢 Proven 板块：`🌀噪声(1/10)`、`⚡性能(1/4)`、`🛡️评测(1/3)`；🔴 0%-Survival 高危板块：`👁️视觉(0/8)`、`🤏接触(0/5)`、`🧠记忆(0/1)`、`🤖RUA(0/4)` |
| **维度 2 · 方法范式** | `paradigm_type` | `T1_THEORY_ZERO_TRAIN`（含 `VLA-06`）、`T2_SYSTEM_WALLCLOCK_LAW`（含 `VLA-02`）、`T3_FORENSIC_POSITION`（含 `BENCH-01`）、`T4_WRAPPER_RETRAIN_OR_AGENT` |
| **维度 3 · 证据层级** | `evidence_tier` | `L5`（3 篇封版） / `L4`（0） / `L3`（0） / `L2`（2） / `L1`（8） / `L0`（22 项止损） |
| **维度 4 · 死因归因码** | `failure_code` | `NONE_SEALED` (3) / `PAUSED_VETO4` (2) / `UNVERIFIED_RESERVE` (8) / `VETO1_TRIVIAL_BEATEN` (5) / `VETO2_STRONG_BACKBONE_IMMUNE` (5) / `VETO3_TOY_OR_PRIVILEGE` (4) / `VETO4_NO_VANILLA_GAIN` (4) / `VETO5_PROXY_DECOUPLED` (1) / `VETO6_FAKE_EMBODIED` (2) / `RED_OCEAN` (1) |

---

## 二、7 大研究方向真实成活率表（全量 35 条统计）

| 大类标签 | 主归属条目数 | 🔒 L5 绿灯封版 | 成活率 (`L5 / 总数`) | L4 主攻 | ⚠️ L3 待返工 | 🟡 L2 / 🟠 L1 暂停与储备 | ⛔ L0 止损/无效冻结 | 当前板块结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **🌀 噪声与流场** | **10** | **1** (`VLA-06`) | **10.0% (`1/10`)** | 0 | 0 | 5 (`VAL-01` 熔断, `REF-01/03/08/10`) | **4** (`FRONTIER-03`, `VAL-02`, `WILD-09`, `REF-02`) | `VLA-06` 封版；`FRONTIER-03 (P81)` 44m 零训练排雷证伪止损 |
| **⚡ 性能与系统** | **4** | **1** (`VLA-02`) | **25.0% (`1/4`)** | 0 | 0 | 0 | **3** (`WILD-01`, `WILD-02`, `WILD-08`) | `VLA-02` 公平 Online-d `n=240` 封版；其余 3 项已冻结 |
| **🛡️ 安全与评测** | **3** | **1** (`BENCH-01`) | **33.3% (`1/3`)** | 0 | **0** | 0 | **2** (`VLA-03`, `REF-06`) | `BENCH-01 Position` 0-GPU 封版；`VLA-03 (P82 v2)` 终局证伪止损 |
| **👁️ 视觉与感知** | **8** | **0** | **0.0% (`0/8`)** | 0 | 0 | 1 (`REF-09`) | **7** (`FRONTIER-02`, `VLA-01/04/05`, `BENCH-02`, `WILD-05/07`) | **全仓最高雷区**：7/8 已止损（含 `FRONTIER-02 P80` 自证伪） |
| **🤏 接触与控制** | **5** | **0** | **0.0% (`0/5`)** | 0 | 0 | 3 (`REF-04/05/07`) | **2** (`WILD-03`, `WILD-04`) | `WILD-03/04` 均已止损，仅余参考储备 |
| **🧠 记忆与长程** | **1** | **0** | **0.0% (`0/1`)** | 0 | 0 | 0 | **1** (`WILD-06`) | `WILD-06` 硬编码改题特权已冻结 |
| **🤖 代码代理 RUA** | **4** | **0** | **0.0% (`0/4`)** | 0 | 0 | 1 (`RUA-03`) | **3** (`RUA-01`, `RUA-02`, `FRONTIER-01`) | `RUA-01/02` 与 `FRONTIER-01` 均已诚实止损 |
| **全仓合计** | **35** | **3** | **8.6% (`3/35`)** | **0** | **0** | **10** | **22** | **终局清盘：3 篇封版交付 + L4/L3 全归零 + Veto 1–4 护航** |

---

## 三、SAC 终审五层处置清单（严禁过分自信措辞）

1. **🔒 L5 · SAC 终审绿灯封版（只读冻结保护区，共 3 篇）**：
   - `VLA-06`（Main，`5dcf711`）
   - `BENCH-01 Position`（Position · 0-GPU，`7a67d0a`；已移除不显著 `n=10 OLS w_Prec` 与已证伪 DAFC 探针线）
   - `VLA-02`（Main，`77d7f31`；已全面替换为公平 `Online-d PI-RTC` `starv=0` 等权 `n=240` 指标）
2. **🔥 L4 · 高优 GPU 主攻（0 项）**：
   - 当前无 L4 在跑主力（原 `FRONTIER-02 GEO-01` 已于 `P80` 诚实自证伪降级 `L0`）。
3. **⚠️ L3 · 待返工整改（0 项，悬案归零）**：
   - 原唯一 `L3` 项 `VLA-03` 已于 `P82 v2`（490 局 $\pi_{0.5}$）实测证伪（扰动集 `60.0% vs Vanilla 58.0%, +2.0 pp, p=1.000`；干净集 `94.0% < 98.0%`）并移入 `⛔ L0`（`FALS-20`）。
4. **🟡 L2 / 🟠 L1 · 熔断暂停或静态储备（10 项）**：
   - `VAL-01`（`P72` 真 RGB 外力 `+0.84 pp` 熔断暂停，已砍除 `DRG` 选模线）、`RUA-03`（待修基线键名）、`REF-01/03/04/05/07/08/09/10`
5. **⛔ L0 · 已止损 / 无效实验冻结（强制沉底标红，22 项）**：
   - `VLA-03 (TV-SCP P82 v2)`、`FRONTIER-03 (VLARL-01 P81)`、`FRONTIER-02 (GEO-01 P80)`、`FRONTIER-01 (P74)`、`RUA-01`、`RUA-02 (P78/P79)`、`WILD-01~09` 全员、`VAL-02`、`BENCH-02`、`VLA-01/04/05`、`REF-02`、`REF-06`。

> 完整 35 条逐项核实指标、SAC 审计要点与处置方案见唯一事实源：[`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md) 与 [`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)。
