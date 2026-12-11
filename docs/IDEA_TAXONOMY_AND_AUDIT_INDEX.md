# Auto-Research 全量 Idea 分类总览与审核索引（7 大方向 × 35 条目 · SAC 终审对齐版）

> **更新时间**：2026-12-12 03:36 CST  
> **唯一事实源**：[`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)（与 [`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md) 及桌面看板 `http://127.0.0.1:8768` 100% 同步；已彻底清除旧版夸大与失真状态）。  
> **只读封版保护区（唯一 3 篇 SAC 终审绿灯）**：
> 1. **`VLA-06`**（ICML 2027 Main，`commit 5dcf711`，`ideas/idea06_flow_tts/manuscript_icml2027/main.pdf`）
> 2. **`BENCH-01 Position`**（ICML 2027 Position · 0-GPU，`commit 7a67d0a`，`experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`）
> 3. **`VLA-02`**（ICML 2027 Main，`commit 77d7f31`，`ideas/idea02_adartc/manuscript_icml2027_official/main.pdf`）

---

## 一、7 大研究方向全景分布矩阵（按 SAC 终审分层统计）

| 大类标签 | 核心研究主题 | 主归属条目数 | L5 绿灯封版 | L4/L3/L2/L1 活跃或储备 | ⛔ L0 止损/无效冻结 | 当前状态核实 |
|---|---|---:|---:|---:|---:|---|
| **🌀 噪声与流场** | Flow Matching 少步去噪、速度场法向恢复、VLA-RL 语义剥离 | **10** | **1** (`VLA-06`) | 6 (`VAL-01` 熔断暂停, `FRONTIER-03`, `REF-01/03/08/10`) | **3** (`VAL-02`, `WILD-09`, `REF-02`) | `VLA-06` 绿灯封版；`VAL-01` 真 RGB 熔断停卡；`VAL-02` 3D SAC 垫底止损 |
| **⚡ 性能与系统** | 异步流分块延迟悬崖、显存卸载、KV Cache 分层、任务前编译 | **4** | **1** (`VLA-02`) | 0 | **3** (`WILD-01`, `WILD-02`, `WILD-08`) | `VLA-02` 公平 Online-d `n=240` 绿灯封版；`WILD-01/02/08` 无效/0 增量全冻结 |
| **👁️ 视觉与感知** | 前馈 3D 自诱导漂移、视角偏移、视觉-语言对齐、遮挡滤波 | **8** | 0 | 2 (`FRONTIER-02` L4 主攻, `REF-09`) | **6** (`VLA-01/04/05`, `BENCH-02`, `WILD-05/07`) | **`FRONTIER-02 (GEO-01)`** 为 Wave 2 唯一高优 GPU 主攻（P77 公开 LIBERO `37×–52×`）；其余 6 项均已止损 |
| **🤏 接触与控制** | 无传感器触觉回声、刚度共振、不可逆悬崖、双臂相位、反面示范 | **5** | 0 | 3 (`REF-04/05/07`) | **2** (`WILD-03`, `WILD-04`) | `WILD-04` 零重力特权玩具已冻结、`WILD-03` 3D 实测证伪 |
| **🛡️ 安全与评测** | 具身基准源码法医审计、序列共形检测、世界模型物理幻觉 | **3** | **1** (`BENCH-01`) | 1 (`VLA-03` ⚠️ L3 待返工) | **1** (`REF-06`) | `BENCH-01 Position` 0-GPU 绿灯封版；`VLA-03` 已摘除虚假 Ready 标签降级返工 |
| **🧠 记忆与长程** | 桌面外部显存、长上下文记忆、跨回合技能库复用 | **1** | 0 | 0 | **1** (`WILD-06`) | `WILD-06` 硬编码改题特权已冻结 |
| **🤖 代码代理 RUA** | 物理精度类型系统、AST 契约、接触思考预算、物理悬垂指针 | **4** | 0 | 1 (`RUA-03` 冻结储备) | **3** (`RUA-01`, `RUA-02`, `FRONTIER-01`) | `RUA-01/02` 与 `FRONTIER-01` 均已诚实证伪止损停卡 |

---

## 二、SAC 终审五层处置清单（严禁过分自信措辞）

1. **🔒 L5 · SAC 终审绿灯封版（只读冻结保护区，共 3 篇）**：
   - `VLA-06`（Main，`5dcf711`）
   - `BENCH-01 Position`（Position · 0-GPU，`7a67d0a`；已移除不显著 `n=10 OLS w_Prec` 与已证伪 DAFC 探针线）
   - `VLA-02`（Main，`77d7f31`；已全面替换为公平 `Online-d PI-RTC` `starv=0` 等权 `n=240` 指标）
2. **🔥 L4 · Wave 2 唯一高优 GPU 主攻（1 项）**：
   - `FRONTIER-02 (GEO-01)`（P77 公开 7-DoF LIBERO 零特权 FK 投影 `37×–52×`，待按 3 条零特权红线排 `P80`）
3. **⚠️ L3 · 待返工整改（冻结 GPU，1 项）**：
   - `VLA-03`（摘除旧版虚假 Ready 标签：非 `IEEEtran` 模板、闭环 `vs Vanilla +3.75 pp, p=0.3915 n.s.`、`π0.5 Flow-Only AUROC=0.2214` 反向、`Early-Stop` 闭环误杀 `12.39%`）
4. **🟡 L2 / 🟠 L1 · 熔断暂停或未启动储备（11 项）**：
   - `VAL-01`（P72 真 RGB 外力 `+0.84 pp` 触顶熔断暂停，已砍除 `DRG` 选模线）、`RUA-03`（待修基线键名）、`FRONTIER-03`（30m 零训练待验）、`REF-01/03/04/05/07/08/09/10`
5. **⛔ L0 · 已止损 / 无效实验冻结（强制沉底标红，19 项）**：
   - `WILD-01~09` 全员、`RUA-01`、`RUA-02 (P78/P79)`、`FRONTIER-01 (P74)`、`VAL-02`、`BENCH-02`、`VLA-01/04/05`、`REF-02`、`REF-06`。

> 完整 35 条逐项核实指标、SAC 审计要点与处置方案见唯一事实源：[`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md) 与 [`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)。
