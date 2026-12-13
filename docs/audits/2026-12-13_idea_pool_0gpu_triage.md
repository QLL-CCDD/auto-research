# Auto-Research v4.0 仓库清盘与存量/候选池 Idea 0-GPU 全量查重与可行性预评估报告

> **审计日期**：2026-12-13 ｜ **审计标准**：`AGENTS.md` + `PLAYBOOK.md` v4.0（`G1–G32`）+ `NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md` + `FALSIFICATION_LESSONS.md`（`FALS-01~36`）+ `P-Accept v3.0`（跨 8 届顶会 19,821 篇本地真录用目录检索）  
> **算力消耗**：**`0.0s` GPU**（纯 0-GPU 查重与 `< 5s` 纯 CPU 零效应负对照）｜ **并发安全**：零触碰 `audit_snapshot_vault` 及在跑主力目录（`W2-07`、`W2-14`、`BENCH-01⊕04`），未修改 `master_idea_ledger.json`（待负责人拍板后统一同步四表）。

---

## 置顶：《冷水四问披露表》（0-GPU 筛查治理版）

| 披露维度 | 本次 0-GPU 筛查诚实核实结论 |
|---|---|
| **Q1. 实测淘汰与幸存结构** | 本次共全量复审 **16 项**（12 项台账非死存量 + 1 项在排主力 `W2-14` 增量复核 + 3 项 `BATCH-E` 未入账新候选）：**🔴 `KILL_0GPU` 直接淘汰 13 项**（存量 11/12 + 新候选 2/3）、**🟡 `REFRAME_HOLD` 暂缓 1 项**（`CHAIN-E1`）、**🟢 `GO_ICML_TIER1` 维持 1 项**（已在排 `W2-14`）、**🟢 `GO_RSS_IROS_TIER1` 仅存 1 项**（`REF-07`，且自带 45 分钟 `Veto-1` 极严熔断门）。 |
| **Q2. 三路查重覆盖与验证口径** | 派发 **4 路完全零共享上下文的独立检索子代理**（`Retriever-1A / 1B` 覆盖 Cluster 1 合计 57 条独立查询；`Retriever-2A / 2B` 覆盖 Cluster 2 合计 73 条独立查询，严格覆盖 `Q1–Q4`）+ **路 3 `P-Accept`** 本地扫描 `ICML 2026 (6,341)`、`ICLR 2026 (5,351)`、`RSS 2025–2026 (373)`、`IROS 2024–2025 (1,819)`、`CoRL 2024–2025 (527)` 共 **14,411** 篇（覆盖全库 42 届 57,750 篇中的全部核心 ML/具身顶会）。**64 篇核心撞车 arXiv ID 经 `export.arxiv.org` 官方 API 100% 实名校验通过**（第三批 28 篇因共享代理 IP 短暂触发 arXiv HTTP 429，以实测 `search_web` arXiv 原页核实并如实标注）。 |
| **Q3. 边界与不确定性（Where This Triage Can Be Wrong）** | ① 0-GPU 查重可以 100% 精准斩杀正面撞车与代码/统计硬伤，但**无法替代真实 3D 闭环物理验证**——唯一幸存储备 `REF-07` 仍有高概率在 45 分钟 Tier-1 Gate-A 中被高频重规划 `h=3` 击穿（参考 `FALS-25`）；② OpenReview 在审匿名稿（如 *Regulating How Much of the Prior Survives*、`MAWS`）无正式 arXiv ID，后续进入 Tier-2 前须重扫最新 arXiv；③ 用户提及的 `F-CatAC` 经全仓文件与全量 `git log` 核查确认仓内不存在（0 命中）。 |
| **Q4. 最小验算规模与资源占用** | 纯 CPU 零效应与统计法医验算：`BD-03` 500 次零效应蒙特卡洛 + 10,000 次有限样本 `Beta(3,30)` + 5-seed 聚类重算耗时 **`3.03 s`**；`CHAIN-E1` 200 状态×8 候选零效应与 `Matched-BCE` 验算耗时 **`1.50 s`**；`P-Accept` 8 届顶会全量 TF-IDF 扫描耗时 **`2.31 s`**。全程 0 秒 GPU。 |

---

## 一、Step 1：仓库物理目录、未提交残留与四表卫生清盘

### 1.1 四表一致性与仓库卫生基线（`lint_repo_hygiene.py` v4）
- **四表同步状态**：`master_idea_ledger.json`、`MASTER_IDEA_LEDGER.md`、`IDEA_TAXONOMY_AND_AUDIT_INDEX.md`、`dashboard/idea_tags.json` **59 条 ID 100% 同步**，当前结构为：
  - `L3_REWORK` 活跃重构（3）：`W2-07`（唯一 Main 主力）、`BENCH-01` ⊕ `BENCH-04`（合并唯一 Position 主力）；
  - `L1_STAGED` 排队待跑（1）：`W2-14`（`P112`，`experiments/w214_atgd_flow/`）；
  - 暂停 / 冻结储备（12）：`VAL-01`（暂停）+ `RUA-03`、`REF-01/03/04/05/07/08/09/10`、`CA-02`、`BD-03`；
  - `L0` 彻底止损/撤稿（43）：`FALSIFIED_STOPPED` 40 项 + `RED_TEAM_KILLED` 3 项（`VLA-06 / VLA-02 / CA-01`）；
  - `sealed_vault = 0`、`frozen_git = 2/2 tracked+clean`、`unregistered_dirs = 0 (48 checked)`、`json_no_bom = 394 files OK`、`overclaim_files = 0`。
- **候选池孤儿编号核查**：
  - `docs/literature/batches/batch_e_corl_or_journals_2026_2027.md` 存在 **3 条未入四表新候选**：`CHAIN-E1`、`CHAIN-E2`、`CHAIN-E3`（均未私建黑户目录，合规）；
  - `W2-11`（`MP-RAZOR`）仅作为 0-GPU `Veto 2` 驳回案例记录于 `PLAYBOOK.md` 与 `IDEA_TAXONOMY_AND_AUDIT_INDEX.md`，无目录、未占四表编号（解释 `W2-10 → W2-12` 跳号）；
  - `WAVE2_CANDIDATES.md`（`W2-01/02/05/06/08`）、`IDEATION_DIVERGENCE_AND_CONTRARIAN_POOL.md`（`WILD-01..09`）、`CONTRARIAN_2026_THREE_CHAINS.md`（`FRONTIER-01/02/03`）、`batch_a`（`CA-01/02/03`）、`batch_d`（`BD-01/02`）中其余条目均已入台账；
  - **`F-CatAC`**：全仓源码/文档及全量 `git log` 检索确认 **0 命中**（该名称未落盘于本仓）。

### 1.2 已完成止损标记补齐（26 个已证伪目录）
清盘发现 43 项已证伪/撤稿条目对应的物理目录中，有 **26 个历史 `FALSIFIED_STOPPED` 目录缺失 `STOP_NOTE.md`**。已依据 `master_idea_ledger.json` 唯一事实源原地补齐标准化 `STOP_NOTE.md`（首行含 `[SAC 审计状态声明]`，注明台账状态、证伪证据与禁重启声明），并通过 `python scripts/lint_repo_hygiene.py` 复验 **`LINT_PASS (v4)`**：
- `experiments/`: `bench02_vpa_pdar`, `exp02_latent_bottleneck_collapse`, `geo01_kms_gl`, `rua01_phase_budget`, `rua02_phytype_runtime`, `rua04_cei_dangling`, `vlarl01_cikl_semantic`, `w201_asym_cam_kv`, `w202_ds_fg`, `w206_sec_clock`, `w209_homo_rms`, `wave2_action_doppler`, `wave2_exflow`, `wild01_elastic_offload` ~ `wild09_ctmc_prophet`（22 个）
- `ideas/`: `idea01_adavfg`, `idea03_tvscp`, `idea04_viewtta`, `idea05_proprio_heal`（4 个）

### 1.3 `audit_preflight.py --active` 四大活跃目录现状（只读观察，未改动）
| 目录 | 错误 / 警告 | 关键状态说明 |
|---|---:|---|
| `experiments/w214_atgd_flow` (`W2-14`) | `0 ERROR / 1 WARN` | `novelty_audit_log.json` 合规（3 路检索/16 查询）；仅缺待 `P112` 完赛后生成的 `audit_manifest.json` |
| `experiments/w207_rl_anatomy` (`W2-07`) | `1 ERROR / 4 WARN` | 正在其他对话重构中（缺 `audit_manifest.json`、旧 `icml2026` 样式与 `G3` 布尔项待改） |
| `experiments/bench01_rank_inversion_dafc` (`BENCH-01`) | `1 ERROR / 7 WARN` | 正与 `BENCH-04` 合并重构中（缺 `audit_manifest.json`、旧稿 `audit.py` 字样与 `G5/G6` 历史脚本告警） |
| `experiments/bench04_wm_evaluator_audit` (`BENCH-04`) | `8 ERROR / 5 WARN` | 正在合并重构中（旧稿缺 `Impact Statement`、`\texttt{tab:...}` 裸标签与缺 `audit_manifest.json`） |

### 1.4 仓库待清理 / 待拍板未提交文件与大缓存清单（未动一字节，待确认）
| 分类 | 路径 | 体积 / 说明 | 建议处置（待拍板） |
|---|---|---|---|
| **A. 已改核心文档（6 项）** | `README.md`、`docs/PLAYBOOK.md`、`docs/CONTRARIAN_2026_THREE_CHAINS.md`、`docs/WAVE2_CANDIDATES.md`、`docs/prompts/wave2_contrarian_prompt_packs.md`、`scripts/lint_repo_hygiene.py` | 含并发对话更新（+91/-56 行） | 确认无冲突后按职责分批提交，不混入本次清理提交 |
| **B. 活跃在跑未跟踪产物（禁删！）** | `experiments/w207_rl_anatomy/results/w207_step1_gateW1_maxsteps200.json`、`run_l40s_w207_step2_lr_sweep.sh`、`experiments/w214_atgd_flow/` | 在跑 `P110 / P112` 主力产物 | **严禁清理**，由对应主力对话管理 |
| **C. 未跟踪文献批次（保留）** | `docs/literature/batches/` (`batch_a`, `batch_d`, `batch_e` 共 6 份 md/json, ~220 KB) | 本次筛选来源文档 | 纳入 Git 归档保留 |
| **D. 已止损目录散乱未跟踪源码/数据** | `experiments/batchd_d3_stein_dare_o2o/` (0.05 MB)、`experiments/batchd_flow_singularities/` (0.19 MB)、`experiments/ca03_latent_momentum/` (0.19 MB)、`experiments/w208_time_arrow/` (0.26 MB)、`experiments/w210_ghost_flow/` (0.35 MB)、`experiments/w212_ao_flow/` (0.15 MB)、`experiments/w213_isoshell_sft/` (0.23 MB) | 均含 `STOP_NOTE.md` 与核心证伪 JSON，体积小 | 保留核心代码与结果 JSON 并纳入 Git 留痕 |
| **E. 已止损目录大体积外部数据缓存（可清理瘦身 ~85 MB）** | `experiments/bench03_harness_identifiability/data/` (**6.1 MB**)、`experiments/bench05_phylogenetic_collapse/data/` (**36.7 MB**)、`experiments/bench06_right_tail_judge_inversion/data/` (**39.9 MB**)、`experiments/bench07_drift_valid_ppi/data/` (**2.4 MB**) | 外部下载原始 csv/parquet/tar.gz（已 gitignore 或未跟踪），止损目录仅需保留 `results/*.json` + `STOP_NOTE.md` + 脚本 | **建议清理上述 4 个已止损目录的 `data/` 原始外部数据缓存（保留 `results/` 与 `STOP_NOTE.md`）**，并提交核心脚本/结果 |
| **F. 拟转止损储备目录（待拍板转 L0 后处理）** | `experiments/bd03_conformal_safety_audit/` (**49.48 MB**，含 18 篇 `data/arxiv_tex/` 与 Panda OBJ 网格 + `__pycache__`)、`experiments/ca02_precontact_aoi/` (0.26 MB) | 若拍板转 `FALSIFIED_STOPPED`，可补 `STOP_NOTE.md` 并清理 `bd03/data/` 与 `__pycache__`（瘦身 ~49 MB） | 待拍板将 `BD-03 / CA-02` 转 `L0` 后同步执行 |
| **G. 死目录零散 `__pycache__`（6 处）** | `ca01_bon_mirage`、`w202_ds_fg`、`idea02_adartc`、`idea03_tvscp`、`idea04_viewtta/scripts`、`idea06_flow_tts` 下的 `__pycache__` | 纯编译字节码垃圾 | 拍板后统一删除（绝不触碰任何 PDF/TeX/JSON） |

---

## 二、Step 2 + Step 3：16 项存量与候选 Idea 三路查重 + 五问法医裁决总表

> **说明**：三路查重 = `Retriever-1A/2A`（独立路 1）∪ `Retriever-1B/2B`（独立路 2）∪ `P-Accept` 本地 8 届顶会 14,411 篇真录用目录检索（路 3）。标有 `✓API` 的 arXiv ID 已通过 `export.arxiv.org` 官方 API 100% 实名校验。

| # | 课题 ID | 来源 | 三路撞车红绿灯 | 最高危撞车文献（已核验） & P-Accept 顶会近邻 | 五把手术刀法医死因 / 生存条件（`Veto 1–9` / `G20–G30`） | 最终分级裁决 | 推荐顶会 & Tier-1 预估 |
|---:|---|---|---|---|---|---|---|
| 1 | **`W2-14` (`ATGD`)** | 在排 `P112` (`L1_STAGED`) | **🟢 GREEN / 🟡 可控** | 2026 下半年无时间步连续门控 `z_in=w(t)z+(1-w(t))sg(z)` 撞车；近邻：`ISS Policy` (`2512.15020`✓API, 主辅分支非时间步)、`Knowledge Insulation` (`2505.23705`✓API)、`Low-Noise FM` (`2509.20952`✓API)、`REPA-E` (`2504.10483`✓API) | 已落盘 3 路 16 查询 `novelty_audit_log.json`，`audit_preflight` `0 ERROR`；`P112` 内置 8 臂与双熔断。**补充提醒**：若过 Tier-1 进 Tier-2，必补静态低编码器学习率 `lr_enc = 0.1×/0.3×` 与 Frozen Encoder 消融（防 Veto-1） | **🟢 `GO_ICML_TIER1`** *(维持现 `P112` 队列)* | **ICML 2027 Main**（30–60m L40S，已在队） |
| 2 | **`REF-07`** | 台账冻结储备 | **🟡 偏 GREEN** *(12 存量唯一幸存)* | **未见 2026 下半年单臂物理堵转下 Action Chunking 跨臂进度互锁撞车**！最近邻 `CTR` (`2610.26507`✓API, Oct'26) 为训练期重排去伪同步，与推理期物理卡滞真失步**正交互补**；P-Accept：`TwinVLA` (ICLR'26)、`Mixture of Horizons` (ICML'26)、`InterACT` (CoRL'24) | 需 45 分钟 Gate-A 硬考两关：① 防 `FALS-25`（强制同场 PK `h=1/3` 高频重规划与双臂等比减速 `Veto1_Uniform_Slowdown` 及 `PACE` `2606.00537`✓API）；② 防经典 DMP 套壳（核心必须落在**在线判别强物理耦合段 vs 可异步解耦段** + 动作块进度互锁）。预期公开 14-DoF `RoboTwin / ManiSkill3` 黄金分辨区 `+7~15 pp` | **🟢 `GO_RSS_IROS_TIER1`** *(严控 45m 熔断门)* | **RSS 2027**（8p 动力学机理）或 **IROS 2027**（6–8p + 1–3m 双屏对比视频） |
| 3 | **`CHAIN-E1`** (`WITHIN-STATE-SAFETY-ADV`) | `BATCH-E` 未入账新候选 | **🟡 偏高危** | 诊断已被 `Detecting Is Not Choosing` (`2611.29553`✓API, CoRL'26 WS) 抢发；动作块验证器已有 `DiVeR` (`2610.04933`✓API)、`VGAS` (`2602.07399`✓API)、`CoVer-VLA` (`2602.12281`✓API)、`DreamAvoid` (`2605.07682`)、`K/V Safety Critic` (NVIDIA, CoRL'26)、`BoN Reward Hacking` (`2611.33398`) | **1.50s 纯 CPU G27/Veto-1 验算击中要害**：零效应下不自嗨（`0.511`），但一旦把 `Pooled-BCE` 放在**同一份配对分岔数据**上训练（`Matched-BCE`），其 `within-state AUROC=0.772` 与 `Within-BT 0.782` 仅差 `+0.010`！原方案存在“配对数据 vs 非配对轨迹”的 `G8` 不对称混杂，且真机难做同态仿真分叉 | **🟡 `REFRAME_HOLD`** *(暂缓上卡)* | 仅在收缩边界并解决无回滚负样本获取 + 绑定 `Matched-BCE` / `DiVeR` 基线后重审（偏 **RSS/IROS**） |
| 4 | **`REF-10`** (`A2A` 惰性死锁) | 台账冻结储备 | **🔴 RED** *(最大防踩坑战果!)* | **6 篇 2026 论文正面合围**：① **`STEP`** (`2602.08245`✓API, ICML'26，**直接揭示 warm-start 物理死锁/停滞并提出速度感知扰动注入**！)；② *Regulating How Much of the Prior Survives*（ICLR'27 OpenReview，**直接调节过时先验权重+噪声尺度**！）；③ `WarmPrior` (`2605.13959`✓API)；④ `MAWS` (ICLR'27)；⑤ `LeaP` (`2606.17408`✓API) & `LAFM` (`2606.23420`✓API)；⑥ P-Accept `RSS 2026 A2A` (`sim=0.6440`) | 旧单路报告 `A_l1pool.md` 曾误判为“唯一黑马”，本次双路并集直接揪出 `STEP` + ICLR'27 过时先验调节双核爆撞车；无顶会核心增量空间，**直接省下 ~8.5h 无效 L40S 烧卡** | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 5 | **`VAL-01`** (`v-CTRC`) | 台账暂停 (`L2`) | **🔴 RED** | `Contractive Diffusion Policies` (`2601.01003`✓API, ICLR'26)、`CDIP` (`2412.07544`✓API)、`Manifold-Stable FM` (`2609.35454`✓API)、`RACE` (`2611.05838`✓API)、`Beyond Validation Loss` (`2611.01565`✓API)、P-Accept `RSS'26 Discounted Liveness OPE` (`sim=0.4022`) | 已耗 ~34h L40S；原始 JSON 复算显示理论无偏 `flow_vctrc_sep` 5-seed 仅 `+2.5 pp (t=0.916 n.s.)` 反输错项 `mid_bad`；真 RGB 外力 `P72` 仅 `+0.84 pp`（`EEF40N -10 pp`）且缺 JSON；`DRG` 剔除稻草人后负相关 `-0.64`（`FALS-15`） | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 6 | **`REF-01`** | 台账冻结储备 | **🔴 RED** | 同 `VAL-01` 离线选模分支（2026.11 三连发 `2611.05838 / 2611.01565 / 2611.00283`✓API + RSS'26 OPE） | 已合并至 `VAL-01` 并经 `FALS-15` 证伪剔除 | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 7 | **`REF-03`** | 台账冻结储备 | **🔴 RED** | `FAFM: Frequency-Aware Flow Matching` (`2606.20135`✓API, Jun'26 连命名撞车)、`Discrete Forcing` (Sep'26)、`CHDP` (Jan'26)、`DFMP`、`STORK` | 撞车 `FAFM` 且 `arXiv:2610.30735`（6 VLA+真机）已实证单步/少步 Euler 基本不输多步，标准基准无显著“1–4 NFE 夹爪失步掉 60%”大现象 | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 8 | **`REF-04`** | 台账冻结储备 | **🟡 高危近 RED** | **`SCRIM: Where Small Mistakes Matter`** (`2610.17709`✓API, CoRL/Oct'26 直接形式化不可逆安全悬崖并重加权 BC)、`RCDH` (`2609.35039`✓API)、`GR-BC` (`2610.20504`✓API)、P-Accept `ICML'26 RiskZero` | 衍生实证 `WILD-03 (Anti-Demo)` 真 3D `Square` 惨跌 `-12.6 pp`（`FALS-08`）；离线纯专家演示无单边不可逆梯度信号，若加仿真交互又直撞 `SCRIM` / `Fail2Progress` / `Rewind-IL` | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 9 | **`REF-05`** | 台账冻结储备 | **🔴 RED** | `Imp-ACT` (`2609.31225`✓API)、`VIDP` (`2608.06210`✓API)、`CompVLA` (`2609.23614`✓API)、`Facet-0` (`2609.01596`✓API)、`Tune to Learn` (`2604.02523`✓API)、`PACE` (`2606.00537`✓API)、P-Accept `ICML'26 Mixture of Horizons` (`sim=0.3575`) | 可变阻抗 + 自适应视域全面红海；且本仓 `W2-06 (FALS-25)` 已实证滞后/降速下高频重规划 `h=3 (83.33%)` 击穿时间重参数化 (`66.67%`)（`Veto-1`） | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 10 | **`REF-08`** | 台账冻结储备 | **🔴 RED** | **`Principal Steering Subspaces (PSS)`** (`2609.33765`✓API, Sep'26 直接揭示潜噪声各向异性并建主转向子空间给 SAC)、`ProAct`、`DLSRL`、`FRS`、P-Accept `CoRL'25 DSRL` | 正面撞车 `PSS`；宿主 `VAL-02 (NSCS)` 真 3D SAC 全面垫底止损（`FALS-14`）；单卡小 batch 稀疏 Flow-RL 全参微调亦被 `W2-12 (FALS-31)` 证伪 | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 11 | **`REF-09`** | 台账冻结储备 | **🔴 RED** | `SuGA` (2026, $\pi_{0.5}$ 模块/噪声层级梯度符号翻转冲突)、`HiMoE-VLA` (`2512.05693`✓API)、`CORAL` (`2603.09298`✓API)、`MAST-VLA`、`SmolVLA-MoE`、`OrthoSkillVLA`、P-Accept `ICLR'26 Residual Feature Integration` (`sim=0.3187`) | 超级红海；3B+ 语言条件 VLA 在 $t=0$ 有文本打破视觉前缀对称性（`FRONTIER-03`），全仓视觉线 `0/8` 存活，且多任务两两混训矩阵远超 L40S Tier-1 预算 | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 12 | **`CA-02`** | 台账冻结储备 (`experiments/ca02_*`) | **🔴 RED** | **`React When You Need To`** (`2609.22587`✓API, 事件触发异步 VLA 推理正面撞车)、`AAC` (`2604.04161`✓API)、`Knowing When to Stop` (`2609.00908`✓API)、`AutoHorizon`、`CA³C`、`PAV`、`How Far Next` | 7 篇 2026 论文围剿；套壳 `AoI` 触犯 `Veto-2 (A+B)`；且依赖 eager FP32 造出的 20Hz 延迟悬崖与 `VLA-02 (FALS-33)` 同根失效（`G20`），Gate-A 漏检 `gripper_only` | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 13 | **`RUA-03`** (`ContractRUA`) | 台账冻结储备 (`experiments/rua03_*`) | **🟡 中高危** | `SafeGate` (`2604.05427`✓API, 执行前 Task Safety Contracts)、`Skill Drift Is Contract Violation` (`2605.10990`)、`VLAs Execute, Code Recovers` (`2611.32245`)、`VerifyLLM` (`2507.05118`✓API)、`SLICEMATE` (`2507.18957`✓API)、FORGE'26 AST 修补 | **源码级三重死刑**：① 两基线因 `obj_x` vs `x` 键名 Bug 全 0% 不可比；② Python 算好精确安全浮点值塞 Prompt 让 LLM 抄写（5 行正则 0-LLM `DryRunPatchAgent` 等价，彻底触犯 `Veto-1`）；③ 即使喂答案 `shift_clearance` 仍崩至 `4.17%`（`66.7%` 碰撞）且为自建玩具（`Veto-3`），RUA 板块 `0/4` 存活 | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 14 | **`BD-03`** (`CP-CertCard`) | 台账冻结储备 (`experiments/bd03_*`) | **🔴 YELLOW-RED** | **`Measuring the Conservatism of Latent Safety Filters`** (`2611.23685`✓API, Nov'26 正面撞车保守度下界)、`ACoFi` (`2604.18482`✓API, L4DC'26)、`Conformal Recovery-Deadline` (`2606.25371`)、`Robust Conformal CBF` (`2606.15366`)、`ENCP`、统计后选择 `2403.03868 / 2602.10018 / 2603.24704`✓API | **3.03s 纯 CPU G27/G29 法医验算实锤击穿**：① `M=32` 下零偏移条件违约超标概率即达 `36.2%`；② 原 JSON 把共享同一 $\hat{q}(\text{seed})$ 的 5×90=450 局当 iid 算 McNemar 刷 `p=4.69e-8`（违 `G29`），按真实聚类（seed 级 $df=4$）重算 `t(4)=2.744, p=0.0517` **不显著**；③ 2/5 seed 违约超标 (`13.3%/16.7%`)、3/5 seed 步数冻结 `73%–93%`（均值 **`51.78% > 50%`**、`safe_sr 41.33%±37.81%`，相对 `flawed_same_split_seer` `McNemar p=1.0` 无优势，违 `Veto-8`），且 Position 配额已缩为 1 篇 | **🔴 `KILL_0GPU`** | 免跑 GPU，转 `FALSIFIED_STOPPED` |
| 15 | **`CHAIN-E2`** (`SILENT-OOD-TANGENT-ANCHOR`) | `BATCH-E` 未入账新候选 | **🔴 RED** | 核心现象被 **`Near-Zero Forgetting Is Not Enough`** (`2611.31511`✓API, Nov'26) **几乎逐字抢发**；方法被 `RobustVLA` (`2511.01331`, 观测 Jacobian 正则)、`RETAIN` (`2512.08333`, VLA WiSE-FT)、`Simple Recipe Works` (`2603.11653`✓API)、`CLARE` (`2601.09512`✓API) 及 P-Accept `RSS 2026 Continual VLA via RFT` (`sim=0.5044`) 围剿 | 现象与方法双撞车，且 1 行权重插值 `WiSE-FT / RETAIN` 在 OOD 保持上构成极难击穿的 `Veto-1` 壁垒 | **🔴 `KILL_0GPU`** | 免建目录，免跑 GPU |
| 16 | **`CHAIN-E3`** (`CHORD-ARC-RECOVERY-SURGERY`) | `BATCH-E` 未入账新候选 | **🔴 RED** | 四路方法撞车：`ISR` (`2606.22907`✓API, 弧长去犹豫)、`TSD` (`2606.23371`, **直接用弧弦比/曲折度筛选**)、`SCIZOR` (`2505.22626`, 片段切除震荡回环)、`ReTVL` (`2606.24633`, 保留自救恢复段)；更遭 `CuraEval` (`2610.38221`✓API) 与 `2606.05588` 提前审计批判 | 纯运动学弧弦比已被 `CuraEval` 与 `2606.05588` 揭示易退化为“长度代理”且难赢 RoboMimic MH 长度/随机子集基线；强依赖夹爪跳变锚点严重受限于抓放任务，且 `CHORD` 重名 | **🔴 `KILL_0GPU`** | 免建目录，免跑 GPU |

> **预计节省无效 GPU 算力**：直接砍掉 `REF-10`（~8.5h）、`VAL-01` 续命（~10h）、`CA-02`（~4h）、`REF-03/04/05/08/09`（~25h+）、`CHAIN-E2/E3`（~12h+）、`RUA-03`（~3h），**合计 0-GPU 前置拦下 `> 60` 小时 L40S 无效烧卡**！

---

## 三、Step 3 纯 CPU 零效应负对照与法医验算留痕（`G27–G30`）

### 3.1 `BD-03` 3.03 秒纯 CPU 零效应与 `G29` 聚类复算实证
- **零效应检验（`iid N(0,1), T=20, M=48, α=0.10, 500 trials`）**：`step_pooled` 步级违约 `0.1030`（准确贴合 `0.10`），回合任意时刻违约 `0.8700 ≈ 1-(1-0.1)^20 = 0.8784`（属零相关下的平凡联合概率，并非“时间自相关独有现象”）；`rollout_sup` 回合违约 `0.0840 ≤ 0.10`。
- **有限样本条件覆盖方差（`M_eff=32, k=30`, `Beta(3,30)` 10,000 抽样）**：即使 0 分布偏移，$\mathbb{P}(\text{cond\_viol} > 0.10) = 36.2\%$、$\mathbb{P}(\text{cond\_viol} > 0.13) = 18.9\%$。
- **`G29` 聚类伪重复击穿（直读 `experiments/bd03_conformal_safety_audit/results/panda_7dof_3d_mujoco_5seed.json`）**：
  - 5 个 seed 的 `certcard_closedloop_rollout` 实测：`viol = [13.33%, 0.0%, 4.44%, 16.67%, 0.0%]`（2/5 突破 10% 上界）；`safe_sr = [85.56%, 13.33%, 22.22%, 78.89%, 6.67%]`（`std = 37.81%`）；`freeze = [1.11%, 86.67%, 73.33%, 4.44%, 93.33%]`（均值 **`51.78% > 50%`**，触犯 `Veto-8`）。
  - 因同 seed 90 局共享同一校准阈值 $\hat{q}(\text{seed})$，原脚本把 450 局当 iid 刷 `McNemar p = 4.69e-8` 违背 `G29`；按真实聚类单元（seed 级配对 $df=4$）复算：`diffs = [0.0, 0.1444, 0.1556, 0.0222, 0.1222]`，**$t(4) = 2.744$（双尾 $p = 0.0517 > 0.05$，不显著）**。

### 3.2 `CHAIN-E1` 1.50 秒纯 CPU `G27` 零效应与 `Matched-BCE` 对照实证
- **Case A（`G27` 零效应：$\beta_{\text{act}} = 0, \sigma_s = 4.0, S=200, N=8$）**：`Pooled-BCE` 出现 `pooled_AUROC = 0.986` vs `within_state_AUROC = 0.560` 撕裂；`Within-BT` 输出 `0.511`（不造假胜，过 `G27`）。
- **Case B（强状态混淆 + 真实动作效应 $\beta_{\text{act}} = 0.6$）**：当 `Pooled-BCE` 与 `Within-BT` 在**完全相同的同态配对分岔数据**上公平训练时，`Pooled-BCE` 的 `within_state_AUROC = 0.772` vs `Within-BT = 0.782`（**仅差 `+0.010`**）。证实原设想必须绑定 **`Matched-BCE`（同配对数据）** 作 `Veto-1` 基线，否则会把“数据配对优势”误当成“中心化优势头算法优势”（`G8`）。

---

## 四、幸存者 `REF-07`（`GO_RSS_IROS_TIER1`）实验规划与预制 `novelty_audit_log.json`

### 4.1 `REF-07` 目标顶会匹配与 45 分钟 L40S Tier-1 生死闸门（未建目录，待拍板）
- **目标出口**：优先 **`RSS 2027`**（8 页正文，强调物理闭链耦合动力学判别机理 + 跨臂进度互锁控制理论）或 **`IROS 2027`**（IEEE `ieeeconf.cls` 6–8 页总长 + 必配 **1–3 分钟双屏对比补充视频**：左屏 `Vanilla / h=3` 单臂遇阻时另一臂强拉撕扯掉落，右屏 `Ours` 在线检测强耦合接触并顺应等待、脱卡后同步完成）。
- **公开 3D 黄金分辨区基准（0% `RoboDojo`）**：14-DoF 双臂 **`RoboTwin` / `ManiSkill3` 双臂强物理耦合任务**（协同抬托盘、双手开盒盖、双手递交、双臂精密插接），在接触/交接期对单臂随机注入真实物理阻尼/外部挡块卡滞。
- **45 分钟 Tier-1 硬熔断（防 `FALS-25` 历史重演）**：
  - 同场 5 臂配对 CRN（`n >= 50`, 严格 FP32）：`Vanilla (h=10)`、`Veto1_HighFreq (h=1/3)`、`Veto1_Uniform_Slowdown (双臂等比减速)`、`Veto1_PACE (2606.00537 速度谷点切块)`、`Ours (在线耦合度判别 + 跨臂相对进度互锁)`；
  - **硬熔断线**：相对 $\max(\text{Vanilla}, \text{HighFreq } h=1/3, \text{Uniform-Slowdown}, \text{PACE})$ 闭环净增益必须 **`≥ +7.0 pp`**（exact McNemar `p < 0.05`），且标称无卡滞工况退化 **`≤ 2.0 pp`**；若 `h=1/3` 在双臂物理卡滞下已能原生自愈（差距 `< +5 pp`），**45 分钟内立刻止损**。

### 4.2 预制符合 v4.0 Schema 的 `novelty_audit_log.json`（待批准建目录后直接落盘）

#### (1) `REF-07` 预制查重日志（`stage: "ideation"`, `verdict: "YELLOW"`）
```json
{
  "idea_id": "REF-07",
  "stage": "ideation",
  "date": "2026-12-13",
  "searchers": [
    {
      "name": "independent_retriever_1a",
      "queries": [
        {"category": "Q1_de_embodied", "query": "\"cross-coupled\" OR \"phase-coupled\" bimanual manipulation \"contact\" OR \"disturbance\" OR \"stall\" trajectory synchronization"},
        {"category": "Q2_model_module", "query": "bimanual \"action chunking\" (\"phase\" OR \"synchronization\" OR \"stall\" OR \"contact\" OR \"coordination\" OR \"drift\") 2024 2025 2026"},
        {"category": "Q2_model_module", "query": "bimanual (\"phase\" OR \"asynchronous\" OR \"progress\" OR \"lag\" OR \"stuck\" OR \"stall\") (\"action chunking\" OR \"VLA\" OR \"diffusion policy\") arxiv 2025 2026"},
        {"category": "Q3_headline_paraphrase", "query": "\"Learn the Task, Not the Schedule\" OR \"JAMB: Joint Action\" OR \"PACE: Phase-Aware Chunk Execution\" arxiv"},
        {"category": "Q4_openreview", "query": "site:openreview.net bimanual (\"action chunking\" OR \"diffusion policy\" OR \"flow matching\") (\"phase\" OR \"synchronization\" OR \"coupling\" OR \"coordination\")"}
      ]
    },
    {
      "name": "independent_retriever_1b",
      "queries": [
        {"category": "Q1_de_embodied", "query": "dynamic movement primitives coupled phase synchronization bimanual contact stall disturbance"},
        {"category": "Q2_model_module", "query": "\"Learning Bimanual Manipulation via Action Chunking and Inter-Arm Coordination\" OR \"JAMB\" OR \"CTR\" bimanual arxiv"},
        {"category": "Q2_model_module", "query": "asynchronous dual-arm action chunking progress-based execution bimanual manipulation 2025 2026"},
        {"category": "Q3_headline_paraphrase", "query": "bimanual phase drift contact resistance interlocking action chunking policy 2025 2026"},
        {"category": "Q4_openreview", "query": "site:openreview.net \"InterACT\" OR \"spurious cross-arm coupling\" bimanual action chunking"},
        {"category": "Q3_headline_paraphrase", "query": "P-Accept local catalog TF-IDF scan: ICML_2026 (6341), ICLR_2026 (5351), RSS_2025-2026 (373), IROS_2024-2025 (1819), CoRL_2024-2025 (527)"}
      ]
    }
  ],
  "hits": [
    {
      "arxiv_id": "2610.26507",
      "title": "Learn the Task, Not the Schedule: Reducing Spurious Cross-Arm Coupling in Bimanual Imitation Learning",
      "date": "2026-10",
      "overlap_level": "high",
      "cited": true,
      "delta_boundary": "CTR operates offline during training via temporal recombination to remove spurious synchronization in uncoupled phases; REF-07 targets online inference-time physical contact stalls in tightly coupled closed-chain bimanual phases by discriminating coupled vs uncoupled segments and interlocking relative chunk progress."
    },
    {
      "arxiv_id": "2606.00537",
      "title": "PACE: Phase-Aware Chunk Execution for Robot Policies with Action Chunking",
      "date": "2026-05",
      "overlap_level": "medium",
      "cited": true,
      "delta_boundary": "PACE truncates chunk execution horizon at predicted kinematic velocity valleys; it does not interlock cross-arm relative physical progress under asymmetric single-arm contact resistance or stall."
    },
    {
      "arxiv_id": "2503.13916",
      "title": "Learning Bimanual Manipulation via Action Chunking and Inter-Arm Coordination with Transformers",
      "date": "2025-03",
      "overlap_level": "medium",
      "cited": true,
      "delta_boundary": "IACE modifies policy network architecture for training-time inter-arm coordination but still executes predicted chunks on a shared open-loop wall clock without runtime stall-aware phase interlocking."
    },
    {
      "arxiv_id": "2606.16490",
      "title": "Robots that Collaborate: Sequential Asymmetric Imitation for Learning Coupled Robot Policies",
      "date": "2026-06",
      "overlap_level": "medium",
      "cited": true,
      "delta_boundary": "Uses training-time sequential asymmetric curriculum rather than inference-time coupling discrimination and relative-progress interlocking for pretrained bimanual chunking policies."
    },
    {
      "arxiv_id": "2609.25322",
      "title": "JAMB: Joint Action-Motion Diffusion for Bimanual Manipulation",
      "date": "2026-09",
      "overlap_level": "low",
      "cited": true,
      "delta_boundary": "Focuses on joint 3D point-track and action diffusion generation rather than online execution-time contact-stall desynchronization."
    }
  ],
  "openreview_attribution_clean": true,
  "verdict": "YELLOW"
}
```

#### (2) `CHAIN-E1` 备查查重日志（当前裁决 `REFRAME_HOLD`，仅备后续收缩切口后复审）
```json
{
  "idea_id": "CHAIN-E1",
  "stage": "ideation",
  "date": "2026-12-13",
  "searchers": [
    {
      "name": "independent_retriever_2a",
      "queries": [
        {"category": "Q1_de_embodied", "query": "\"within-state\" OR \"state confounding\" AUROC \"failure prediction\" OR \"safety critic\" OR \"reward model\" pairwise advantage BCE"},
        {"category": "Q1_de_embodied", "query": "\"Bradley-Terry\" OR \"pairwise\" \"advantage\" vs \"BCE\" \"state confounding\" reward model critic arxiv"},
        {"category": "Q2_model_module", "query": "VLA \"test-time\" action selection OR \"failure prediction\" OR \"verifier\" world model 2025 2026"},
        {"category": "Q3_headline_paraphrase", "query": "\"action advantage\" OR \"group-centered\" OR \"mean-centered\" action selection VLA diffusion flow 2025 2026"},
        {"category": "Q4_openreview", "query": "site:openreview.net VLA failure prediction test-time action selection verifier safety critic"}
      ]
    },
    {
      "name": "independent_retriever_2b",
      "queries": [
        {"category": "Q1_de_embodied", "query": "state-value confounding reward safety critics within-state preference ranking vs binary classification"},
        {"category": "Q2_model_module", "query": "\"Detecting Is Not Choosing\" 2611.29553 VLA safety within-state action ranking"},
        {"category": "Q2_model_module", "query": "\"DiVeR\" OR \"VGAS\" OR \"CoVer-VLA\" Best-of-N action chunk verifier VLA 2026"},
        {"category": "Q3_headline_paraphrase", "query": "contrastive safety verifier action chunk selection vision-language-action policies 2025 2026"},
        {"category": "Q4_openreview", "query": "site:openreview.net within-state action ranking safety critic VLA world model"}
      ]
    }
  ],
  "hits": [
    {
      "arxiv_id": "2611.29553",
      "title": "Detecting Is Not Choosing: What a World Model Needs to Keep a VLA Policy Safe",
      "date": "2026-11",
      "overlap_level": "high",
      "cited": true,
      "delta_boundary": "Must abandon any 'first to diagnose pooled vs within-state AUROC collapse' claim; must focus strictly on non-privileged matched-pair safety advantage learning vs Matched-BCE on identical data."
    },
    {
      "arxiv_id": "2610.04933",
      "title": "DiVeR: Decision-Critical Verifier Learning for VLA Test-Time Scaling",
      "date": "2026-10",
      "overlap_level": "high",
      "cited": true,
      "delta_boundary": "DiVeR reweights task-success verifiers at decision-critical states; CHAIN-E1 targets non-target physical collision avoidance (Safe-SR) with frozen VLA prefix features and must beat DiVeR-style and Matched-BCE baselines."
    },
    {
      "arxiv_id": "2602.12281",
      "title": "Scaling Verification Can Be More Effective than Scaling Policy Learning for Vision-Language-Action Alignment",
      "date": "2026-02",
      "overlap_level": "medium",
      "cited": true,
      "delta_boundary": "CoVer-VLA trains a contrastive verifier for task/instruction alignment; CHAIN-E1 must demonstrate distinct physical-safety advantage without privileged simulator branching."
    },
    {
      "arxiv_id": "2602.07399",
      "title": "VGAS: Value-Guided Action-Chunk Selection for Few-Shot Vision-Language-Action Adaptation",
      "date": "2026-02",
      "overlap_level": "medium",
      "cited": true,
      "delta_boundary": "VGAS focuses on task value ranking for few-shot adaptation rather than state-confounded safety collision filtering."
    }
  ],
  "openreview_attribution_clean": true,
  "verdict": "YELLOW"
}
```

---

## 五、待负责人拍板确认清单（确认后一键执行同步与清理）

1. **台账批量瘦身（11 项存量正式转 `FALSIFIED_STOPPED`）**：将 `VAL-01`、`REF-01`、`REF-03`、`REF-04`、`REF-05`、`REF-08`、`REF-09`、`REF-10`、`CA-02`、`RUA-03`、`BD-03` 统一在四表（`master_idea_ledger.json`、`MASTER_IDEA_LEDGER.md`、`IDEA_TAXONOMY_AND_AUDIT_INDEX.md`、`dashboard/idea_tags.json`）转为 `FALSIFIED_STOPPED`（`L0_STOPPED`），并为 `exp01_restoring_field_blindspot`、`rua03_contract_memory`、`ca02_precontact_aoi`、`bd03_conformal_safety_audit` 补齐 `STOP_NOTE.md`，将 `CHAIN-E2/E3` 记入止损记录（不建目录）。
2. **仓库未提交/大缓存清理**：清理 `bench03/05/06/07` 与 `bd03`（若确认转止损）下的外部下载 `data/` 缓存（合计瘦身 **~134 MB**，100% 保留 `results/*.json`、脚本与 `STOP_NOTE.md`），并清理 6 处死目录 `__pycache__`；保留并归档 `docs/literature/batches/` 与所有合法 `STOP_NOTE.md`；零触碰在跑主力（`W2-07` / `W2-14` / `BENCH-01⊕04`）及 `audit_snapshot_vault`。
3. **下一步研发排期建议**：集中全部 L40S 算力保 **`W2-07`（`P110`）+ 合并 Position（`P113`）+ `W2-14`（`P112`）** 三条核心线；是否批准为全存量唯一幸存者 **`REF-07`** 新建目录并准备 45 分钟 `RSS / IROS 2027` Tier-1 熔断实验？
