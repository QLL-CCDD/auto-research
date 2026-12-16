> **🧨 2026-12-13 Auto-Research v4.0 红队审计与 0-GPU 存量清盘总公告**：原 5 篇同源自评 L5 封版全部解除（`sealed_vault=0`）。全仓 59 条经独立红队审计与 0-GPU 三路去壳防撞车清盘后，仅保留 **3 条现役高 ROI 主线**：`W2-07`（唯一 Main，`L3_REWORK`）、`BENCH-01 ⊕ BENCH-04`（合并唯一 Position，`L3_REWORK`）、`W2-14 (ATGD)`（唯一新上卡候补，`L1_STAGED` 排 `P112`）；其余 55 条均已清盘冻结为 `L0`（详见 [`2026-12-13 0-GPU 预审报告`](audits/2026-12-13_0gpu_inventory_and_precheck_audit.md)）。

# Auto-Research 全量 Idea 分类总览与审核索引（7 大方向 × 59 条目 · v4.0 红队门禁 G1–G32 · `sealed_vault=0`）

> **更新时间**：`2026-12-13 14:05 CST`  
> **唯一事实源**：[`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)（与 [`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md)、[`dashboard/idea_tags.json`](../dashboard/idea_tags.json) 及桌面看板 `http://127.0.0.1:8768` 全量 59 条 100% 同步；受 [`scripts/lint_repo_hygiene.py`](../scripts/lint_repo_hygiene.py) v4 与 [`scripts/audit_preflight.py`](../scripts/audit_preflight.py) 双门禁守卫）。  
> **全仓最新结构**：总计 **59 条** ＝ **`L5` 封版 `0` 篇（红队 G17 + P-Accept G31/G32 准入制）** ｜ **`L3_REWORK` `3` 条目（2 篇重构主力：`W2-07` + `BENCH-01 ⊕ BENCH-04`）** ｜ **`L1_STAGED` `1` 项（`W2-14 ATGD` 排 `P112`）** ｜ **`L2 / L1_RESERVE` `0` 项（12 项历史储备已 0-GPU 清退）** ｜ **`⛔ L0` 止损/撤稿/清退冻结 `55` 项**。

---

## 一、九道一票否决筛选硬槛（Veto 1–9）与 100 分准入卡（Schema v4.0 / PLAYBOOK §14 校准版）

结合全仓证伪/红队撤稿复盘（[`docs/FALSIFICATION_LESSONS.md`](FALSIFICATION_LESSONS.md) `FALS-01` ~ `FALS-36` + 0-GPU 前置否决 `W2-05 / W2-11`）与 [`docs/PLAYBOOK.md §11–14`](PLAYBOOK.md)，任何新课题或进入下一阶段的实验触犯以下任意一条，**直接一票否决停卡**：

| 硬槛编号 | 一票否决触发条件 | 典型反例教训 |
|---|---|---|
| **Veto 1｜平凡基准可解与统计覆盖破产否决** | 若存在 **≤ 10 行解析几何、缓存 $z(0)$、固定视角、`stateless`、1 行正则去否定、EKF、单模型 `LazyReplan`、零校准在线均值+Hadamard、平凡硬去重 `Res_Hard_Dedup`、同频 EMA 慢放 + `h=3` 双对照、同 $k$ 粒子平凡独立采样均值/单粒子对照、或视频验证器三重平凡控制（固定 `Uniform-M` 帧长 / 零参数 `pixel_l2` / 静态末帧或首尾两帧 `endpoint`）** 即可持平/击败，或漂移下 95% CI 覆盖率欠标 `> 3 pp`，直接否决。 | `W2-08 (P102)`（单向 `Uniform-M` AUROC `0.8888 > ours 0.7666`；`BoN4_SR` `pixel_l2 88.89%` & `endpoint_odd 88.89% > ours 72.22%/83.33%`）、`W2-10 (P101)`、`BENCH-05/07 (FALS-28)`、`W2-09 (FALS-26)`、`BD-01 (FALS-27)`、`W2-06 (FALS-25)`、`W2-05`、`W2-03`、`RUA-02`、`FRONTIER-01/02` |
| **Veto 2｜强基座原生免疫、零效应、统计底线与去具身外壳查重否决** | 若在 **3B+ 强基座上原生免疫**、大规模实测主现象接近零效应/不显著、真实漂移下统计覆盖率低于标称水平 `> 3 pp`、安全证书靠高频冻结（`> 50%`）换取退化闭环效用，或**剥离机器人/VLA 领域名词直查纯 ML 核心算子后与 2024–2026 通用 ML/LLM/CV 文献正面撞车（A+B Domain Transfer）**，直接零成本否决。 | `W2-11 (MP-RAZOR, 0-GPU 拦截)`（剥壳查重撞车 `arXiv:2605.20296` *Spectral Unforgetting* & CVPR'25 `arXiv:2412.00081` *Task Singular Vectors*，0 代码/0 GPU 驳回）、`BENCH-06/07 (FALS-28)`、`BD-03`（`75.56%` 冻结）、`CA-03 (FALS-27)`、`VLA-04/05`、`BENCH-02`、`FRONTIER-03` |
| **Veto 3｜无零特权公开 3D 路径或文献严重撞车否决** | 若无法在 **100% 零特权（禁偷喂专家预热/改题硬编码）** 下挂载公开 3D 强基准（MetaWorld-MT50 / ManiSkill3 / CALVIN / RoboTwin / RoboMimic / SimplerEnv / RLBench / LIBERO；**⛔ 新任务禁用 `RoboDojo`，历史已封存结果除外**），或与近期文献大面积直接撞车，直接否决。 | `BENCH-03 (FALS-28)`、`BD-02 (FALS-27)`、`WILD-02/04/05/06` |
| **Veto 4｜闭环净增益不足否决** | 若对不折腾公平 `Vanilla` 基线的**公开 3D 闭环净增益 < +7 pp（或统计不显著）且无 ≥ 1.5× 无损加速**，直接否决止损。 | `W2-01 (FALS-22)`、`W2-02 (FALS-23)`、`VLA-03 (FALS-20)`、`VAL-01`、`VAL-02` |
| **Veto 5｜开环代理指标脱钩、模式平均与视频混杂陷阱否决** | 严禁仅凭开环误差、帧间相对漂移、相邻动作块数值微分、离流形 MSE、无验证器几何中心/对偶平均代理指标，或未剥离帧长/像素运动量/静态快照混杂的视频打分替代真实 3D 闭环成功率（`SR`）判 GO 或扩表。 | `W2-08 (P102)`（21.9m 触发 `EARLY_STOP_GATE_A2_VETO5`）、`W2-10 (P101)`（闭环模式平均倒跌 `-6.25 pp`）、`W2-04 (Action-Doppler / FALS-24)`、`WILD-09`、`FRONTIER-02` |
| **Veto 6｜伪具身跨学科移植否决** | 严禁把纯文本 LLM / KV Cache / 纯图像推理系统技巧贴上“具身/VLA”标签，而无真实物理接触/闭环控制动力学耦合。 | `WILD-01`、`WILD-08` |
| **Veto 7｜代数恒等、挑题偏置与长度截断否决** | 严禁把对称/反对称代数恒等式计入主胜绩、严禁从历史日志事后挑题在同 `trial` 复测（`Double-Dipping`）、严禁把时长敏感轨迹预压成同一固定帧数破坏时间信号。 | `CA-03 (FALS-27)`、`W2-08 (TIME-ARROW)` |
| **Veto 8｜同轨同模板拆篇饱和与安全护盾过冻结否决** | 同届顶会 **Position Track 全仓硬配额 $\le 2$ 篇**（禁止同模板 `*-Card` 批量拆篇），且安全护盾冻结率 `> 50%` 或跨 seed 方差失控直接否决/封存。 | `BD-03`（`75.56%` 步数冻结，叠加 Position 配额限制封存 `L1_RESERVE`）；`CA-02`（与 `VLA-02` 同抢 20Hz 异步延迟赛道封存 `L1_RESERVE`） |
| **Veto 9｜爆炸提升未排雷、致残基线衬托、饱和榜混池与人造退化否决（v4.0）** | ① 出现 `ΔSR ≥ +20 pp`、相对 `≥ 2×` 或基线 `< 20%`（如 `12%→92%`）却未完成 7 步 bug 排雷与独立 agent 复核（`EXPLOSIVE_GAIN_HOLD`）；② 强迫异构基线共享不适配 `lr`/截断软窗导致微调后低于 `Init/SFT > 3 pp` 的退化伪对比（净增益必须相对 $\max(\text{Init/SFT}, \text{同视域 Vanilla}, \text{独立调优强基线})$ 计算）；③ 在基线 `≥ 85%` 的已刷爆榜单宣称准确率突破、强弱骨干不等量混池凑显著性，或靠人造退化悬崖（不用标准编译/BF16 推理栈、强加合成偏置/饥饿截断）制造虚假大涨；④ 把单模型/精选子集/小样本（`n < 50` 或 `W+L < 10`）或跨代模型错配的局部结论夸大为普适定律，或缺失置顶《冷水四问披露表》。 | `VAL-01 (FALS-15)`、`VLA-06 (FALS-32)`、`VLA-02 (FALS-33)`、`CA-01 (FALS-34)`、`W2-07`（旧 `+47.0 pp` 系未调优 LoRA 崩盘差值，现 `L3_REWORK`）、`BENCH-04`（44 轴挑 14 轴与跨代配对，现合并 `L3_REWORK`） |

### Schema v3.2 新增实施细则（Veto 1 / Veto 5）：多模态流/扩散策略反模式平均筛选准则（Anti-Mode-Averaging Rule）

> **闭环实证依据**：① `CA-01` 盲核证实无验证器 `L2-Medoid` 几何中心选择器在 `Pi0.5` 双阶段倒跌 `-6.25 pp`、在 `Pi0` 倒跌 `-3.12 pp / 0.0 pp`；② `W2-10 (GHOST-FLOW)` 在 `l40s-1` 27 分钟 `n=32` Gate A 盲核（`P101`）证实对偶粒子平均 `ours_equi_anti2_k5 = 65.62%` 与平凡独立双样本均值 `veto1_indep2_k5 = 65.62%` 打平（`+0.0 pp`），`ours_ghost_anti2_k5 = 56.25%` 较单流 `62.50%` 倒跌 `-6.25 pp`。

1. **高危前置打标**：凡在多模态流匹配 / 扩散动作空间中提出**无验证器欧氏均值、对偶噪声平均或几何中心共识（Medoid / Centroid）**的新 Idea，立项时一律默认标记为 **`High-Risk Mode-Averaging`**。
2. **强制平凡双基准与 30 分钟硬熔断**：此类课题在立项与首轮 `n=32` Gate A 中**必须强制同时包含「同 $k$ 粒子平凡独立采样均值基准」与「单粒子基准」**；凡未在真实 3D 闭环上**严格击败全部平凡基准**者，一律在 **30 分钟内判 `④彻底止损`（`L0_STOPPED`）**，严禁将其包装成“显著改进”或扩跑全量基准。

### Schema v3.3 新增实施细则（Veto 1 / Veto 5）：视频/VLM 验证器三重混杂否决细则（Video-Verifier Tri-Confounder Rule）

> **闭环实证依据**：`W2-08 (TIME-ARROW)` 在 `P102` 经 `21.9` 分钟盲核触发 `EARLY_STOP_GATE_A2_VETO5`：离线 `AUROC` 上单向固定帧长基线 `veto1_uniform_m_logodds = 0.8888 > ours_timearrow = 0.7666`；真实 3D 闭环 `BoN4_SR` 上零参数 `veto1_pixel_l2 = 88.89%` 与 2 帧 `endpoint_odd = 88.89%` 均显著击败 `ours = 72.22% / 83.33%`。

一切声称利用视频时序、物理因果或过程进度的 VLM / 多模态验证器 Idea，立项与首轮 Gate-A **必须同时通过以下三项平凡混杂控制检验；任一平凡控制未被严格击败，直接判 `④彻底止损`（`L0_STOPPED`）**：
1. **① 帧长消除控制**：固定 `Uniform-M` 帧数采样，彻底消除成功早停带来的轨迹帧长泄漏偏差；
2. **② 零参数运动量控制**：直接对比零参数帧间像素变化量 `pixel_l2` 或本体状态位移；
3. **③ 静态快照控制**：直接对比单末帧 `final_frame` 与首尾两帧 `endpoint` 静态快照打分。

### Schema v3.4 新增实施细则（Veto 2）：去具身外壳核心算子查重铁律（De-Embodied Core-Operator Novelty Rule）

> **0-GPU 拦截实证**：`W2-11 (MP-RAZOR：对 $\Delta W$ 做 Gavish-Donoho 奇异值阈值剥离 MP 谱白噪声以事后恢复遗忘)` 经 SAC 剥壳查重，直接抓出与 `arXiv:2605.20296`（*Spectral Unforgetting*, `DG-Hard` on $\Delta W$）及 CVPR 2025 `arXiv:2412.00081`（*Task Singular Vectors*）100% 正面撞车，在 **0 代码、0 GPU、0 新建目录** 阶段直接行使 `Veto 2` 零成本驳回。

- **剥壳查重强制流程**：严禁仅用 `"VLA / Robotics / Embodied" + <方法词>` 检索新颖性；立项前必须**剥离全部机器人/VLA 领域名词**，直接用纯 ML 数学对象与核心算子组合（如 `"Gavish-Donoho" + "forgetting" + "\Delta W"`）检索 2024–2026 LLM / CV / 通用 ML 文献；凡已有通用 ML 论文发表相同算子而仅迁移至 VLA checkpoint 者，一律按 **`Veto 2 (A+B Domain Transfer)`** 零成本否决（`PLAYBOOK v3.4 §13.8`）。

### Schema v3.5 / v3.6 校准细则（FALS-31 & 两级 L40S 真实训练算力闸门）

> **闭环实证依据**：`W2-12 (AO-Flow)` 在 `P105`（单任务 `basketball-v3`, `G=12` 稀疏 0/1 在线 Flow-SDE GRPO, `76.3 min`）触发 Fuse-1：无锚点小批稀疏奖励下 5/5 解冻全 300M 臂坍缩至 `0.0%`；而结构化低维/锚定训练（如进入 `L3_REWORK` 补齐独立调优 `LoRA` 对照的 `W2-07`）须严格以相对 $\max(\text{Init/SFT}, \text{同预算 Vanilla}, \text{独立调优强基线})$ 的真实净增益考核。

1. **精准校准 `FALS-31` 禁止边界（防误杀正规训练）**：仅禁止“无 KL/速度锚点 + `G <= 16` 极小批稀疏 0/1 奖励下直接裸跑 $10^8+$ 全参 AdamW”；**明确放行并鼓励**在 `L40S (48GB)` 上开展：(a) 离线数据集大 Batch（`B = 64–256`）监督 / 蒸馏 / 离线 RL（IQL / AWAC / Offline-to-Online RL）全参或 LoRA 训练；(b) 梯度累积大有效 Batch（`G >= 64`）+ 显式参考流场锚定（KL / Velocity Anchor）或结构化子空间在线微调。
2. **L40S 两级训练算力闸门（`PLAYBOOK v3.6 §13.10`）**：
   - **Tier-1 训练机制探针（`30–60 min` L40S）**：支持 2,000–5,000 步真实训练学习曲线探针 + 3D 闭环验证，须稳定超越初始基座并严格击败同预算 `Veto-1` 平凡基线；
   - **Tier-2 完整顶会实证（`2–10 hours` L40S）**：过 Tier-1 后批准多基准 `>= 3 seeds` 完整训练与配对闭环主表（严守仅用 `l40s-1`、严禁 `4090/5090`、零 `RoboDojo`、严格 FP32、`Veto 1/2/5/8` 标准不变）。

### 100 分准入卡（通过 Veto 1–9 及 v4.0 红队细则后按总分排上卡优先级，≥ 75 分准入）

| 评估维度 | 满分 | 评分标准 |
|---|---:|---|
| **1. 真实机理、满配基线净增益与失效边界** | 25 | 在 `25%–75%` 分辨区基准上相对 $\max(\text{Init}, \text{同视域 Vanilla}, \text{独立调优强基线})$ 取得 `+5 ~ +15 pp` 稳健净增益，代码与公式逐行一致，显式披露失效边界（拒绝迎合 AI 审稿的浮夸叙事与 `≥20 pp` 虚高噱头） |
| **2. 强基座公开 3D 闭环可证伪速度** | 25 | Tier-1 (`30–60 min` L40S) 内即可在公开 3D 分辨区基准 + 强基座出零特权真实学习曲线与配对 CRN 铁证（饱和榜 `≥85%` 仅作非劣效护栏，禁人造退化造题） |
| **3. 抗平凡基准与单变量控制清洁度** | 20 | 显著胜过同视域 `Vanilla` + 同预算 `Veto-1` 平凡上界 + 独立调优异构基线，单变量对齐、零 hack、零黑户目录 |
| **4. 范式赛道胜率与双路查重安全垫** | 15 | 瞄准 ICML 2027 Main Track 硬核训练/理论机理，上卡前完成双独立 agent 四类查询（去具身外壳 + 同模块 + headline 改写 + 近 6 月/OpenReview）并落盘 `novelty_audit_log.json` 无 `RED` 撞车 |
| **5. 算力 ROI、样本量底线与红队抗击穿度** | 15 | 单张 L40S 48GB 在 Tier-2 (`2–10h`) 内可收齐 `>= 3 seeds`、单切片 `n >= 50`（`W+L >= 10`）+ 单骨干独立 Holm/Bootstrap 主表，置顶《冷水四问披露表》经独立红队零硬伤 |

### 四维正交分类 Schema v4.0（同步落盘于 [`dashboard/idea_tags.json`](../dashboard/idea_tags.json)）

| 正交维度 | 字段名 | 枚举值与当前 59 题精确分布（2026-12-13 清盘后） |
|---|---|---|
| **维度 1 · 研究大类** | `primary` + `risk_zone` | 🟡 仍有现役主线板块：🌀噪声与流场 (`2/20`: `W2-07` `L3_REWORK`, `W2-14` `L1_STAGED`)、🛡️安全与评测 (`2/11`: `BENCH-01`/`BENCH-04` 合并 `L3_REWORK`)；🔴 已清零板块：⚡性能(`0/9`)、👁️视觉(`0/8`)、🤏接触(`0/6`)、🧠记忆(`0/1`)、🤖RUA代理(`0/4`) |
| **维度 2 · 方法范式** | `paradigm_type` | `T1_THEORY_ZERO_TRAIN`（含 `W2-07` 重构、`W2-14` 真训练备码）、`T2_SYSTEM_WALLCLOCK_LAW`、`T3_FORENSIC_POSITION`（含 `BENCH-01 ⊕ BENCH-04` 合并重构）、`T4_WRAPPER_RETRAIN_OR_AGENT` |
| **维度 3 · 证据层级** | `evidence_tier` | `L5` (`0`, `sealed_vault=0`) / `L4` (`0`) / `L3_REWORK` (`3`: `W2-07`, `BENCH-01`, `BENCH-04`) / `L2` (`0`) / `L1_STAGED` (`1`: `W2-14`) / `L1_RESERVE` (`0`, 12 项历史老储备已于 0-GPU 预审清退) / `L0` (`55` 项止损/撤稿/清退冻结) |
| **维度 4 · 死因归因码** | `failure_code` | `VETO1_TRIVIAL_BEATEN` (15) / `RED_OCEAN` (10) / `VETO4_NO_VANILLA_GAIN` (8) / `VETO2_STRONG_BACKBONE_IMMUNE` (6) / `VETO3_TOY_OR_PRIVILEGE` (6) / `RED_TEAM_KILLED` (3) / `RED_TEAM_REWORK` (3) / `VETO6_FAKE_EMBODIED` (2) / `VETO5_PROXY_DECOUPLED` (2) / `VETO2_STATISTICAL_INVALIDITY` (2) / `VETO8_TEMPLATE_SATURATION` (1) / `UNVERIFIED_RESERVE` (1) |

---

## 二、7 大研究方向真实状态分布表（全量 59 条 · 2026-12-13 v4.0 清盘实况）

| 大类标签 | 主归属条目数 | 🔒 L5 封版 | 🔧 L3 重构 | 🟠 L1 排队 | ⛔ L0 止损/撤稿/清退 | 当前板块实时结论 |
|---|---:|---:|---|---|---|---|
| **🌀噪声与流场** | **25** | 0 | **1** (`W2-07`) | **2** (`NV8-05`, `NV8-06`) | **22** (`BD-01`, `BD-02`, `CA-03`, `FRONTIER-03`, `NV8-01`, `NV8-02`, `NV8-04`, `REF-01`, `REF-02`, `REF-03`, `REF-08`, `REF-10`, `VAL-01`, `VAL-02`, `VLA-06`, `W2-02`, `W2-03`, `W2-10`, `W2-12`, `W2-13`, `W2-14`, `WILD-09`) | **Main Track 主力板块**：`W2-07`（唯一 Main 重构）与 `W2-14 (ATGD)`（三路查重 0 撞车排 `P112`）；其余 18 项已止损/撤稿/清退（含 `VAL-01/REF-01` 撞 `MSFM+RACE`、`REF-10` 撞 `STEP+WarmPrior`、`REF-03` 撞 `OneRobo+FAFM`、`REF-08` 败 `ResiP`）。 |
| **⚡性能与系统** | **9** | 0 | 0 | 0 | **9** (`CA-02`, `VLA-02`, `W2-01`, `W2-04`, `W2-05`, `W2-09`, `WILD-01`, `WILD-02`, `WILD-08`) | 全员 9/9 清零：`VLA-02` 红队撤稿（`FALS-33`），`CA-02` 经 0-GPU 预审被 `2609.22587 + #26172 + 2612.16123` 三面撞车清退。 |
| **👁️视觉与感知** | **8** | 0 | 0 | 0 | **8** (`BENCH-02`, `FRONTIER-02`, `REF-09`, `VLA-01`, `VLA-04`, `VLA-05`, `WILD-05`, `WILD-07`) | **全仓最高雷区（0/8 存活）**：`REF-09` 命中 ICLR'26 真录用与 `HiMoE-VLA/CORAL` 清退。 |
| **🤏接触与控制** | **49** | 0 | 0 | **4** (`NV1-61`, `NV3-07`, `NV9-07`, `REF-07`) | **45** (`NV1-01`, `NV1-08`, `NV1-14`, `NV1-26`, `NV1-28`, `NV1-33`, `NV1-38`, `NV1-53`, `NV1-54`, `NV1-55`, `NV1-56`, `NV1-57`, `NV1-58`, `NV1-59`, `NV1-60`, `NV3-01`, `NV3-02`, `NV3-03`, `NV3-04`, `NV3-05`, `NV3-06`, `NV4-02`, `NV4-08`, `NV4-12`, `NV5-01`, `NV5-02`, `NV5-03`, `NV5-04`, `NV5-06`, `NV5-08`, `NV5-12`, `NV6-01`, `NV7-02`, `NV8-03`, `NV9-01`, `NV9-02`, `NV9-03`, `NV9-04`, `NV9-05`, `NV9-06`, `REF-04`, `REF-05`, `W2-06`, `WILD-03`, `WILD-04`) | 留存唯一储备 `REF-07`（转 `RSS/IROS 2027`，与 `CTR 2610.26507` 正交互补，自带 45m `h=1/3` 熔断门，不占 ICML 算力）；`REF-04/05` 均已 0-GPU 清退。 |
| **🛡️安全与评测** | **22** | 0 | 0 | **1** (`NV7-03`) | **21** (`BD-03`, `BENCH-01`, `BENCH-03`, `BENCH-04`, `BENCH-05`, `BENCH-06`, `BENCH-07`, `CA-01`, `NV4-06`, `NV4-07`, `NV4-09`, `NV4-11`, `NV4-13`, `NV4-14`, `NV4-15`, `NV4-16`, `NV4-17`, `NV7-01`, `REF-06`, `VLA-03`, `W2-08`) | **Position Track**：`BENCH-01 ⊕ BENCH-04` 已止损，ICML 2027 Position 名额已释放；`BD-03` 因撞 `2611.23685` + `75.56%` 冻结 + Veto 8 清退；`CA-01` 红队撤稿（`FALS-34`）。 |
| **🧠记忆与长程** | **6** | 0 | 0 | **1** (`NV2-07`) | **5** (`NV2-01`, `NV2-02`, `NV2-03`, `NV2-05`, `WILD-06`) | 蓝海破冰：`NV2-01 (CQ-Regret)` 过三路查重 + 4.83s CPU G27 零效应验算进入 Tier-1；`WILD-06` 保持冻结。 |
| **🤖代码代理RUA** | **4** | 0 | 0 | 0 | **4** (`FRONTIER-01`, `RUA-01`, `RUA-02`, `RUA-03`) | 全员 4/4 清零：`RUA-03` 撞 ICLR'27 `CAPSULE` 且源码 Python 喂精确答案触 Veto-1 清退。 |
| **全仓合计** | **123** | **0** (`sealed_vault=0`) | **1** | **8** | **114** | **100% 物理目录纳管，ICML 算力全集中于三大主力，`REF-07` 留作 RSS/IROS 2027 唯一条件储备** |
---

## 三、v4.0 清盘后五层处置清单（严禁过分自信措辞）

1. **🔒 L5 · 独立红队 + P-Accept 双核封版区（`sealed_vault = 0`）**：原 5 篇同源自评封版已全部解除；后续仅接收通过 `G1–G30` 验真（`0 ERROR`）+ `G17` ≥2 路独立双盲红队 + `G31/G32` `P-Accept` 同行锚定盲审的稿件。
2. **🔧 L3_REWORK · 唯二在改重构主力（3 条目 → 2 篇 ICML 2027 稿）**：**`W2-07`**（唯一 Main Track 重构，沿 `2026-12-13_w207_rebuild_task_guide.md` 推进）与 **`BENCH-01 ⊕ BENCH-04`**（合并为唯一 Position Track，沿 `2026-12-13_position_merged_rebuild_task_guide.md` 推进）。
3. **🟠 L1_STAGED · 唯一新上卡候补（1 项）**：**`W2-14 (ATGD)`**（`experiments/w214_atgd_flow/`，排 `P112`；已过 3 路查重 + 6 大顶会 12,560 篇真录用库横扫 0 算子撞车，30–60 分钟 Tier-1 闭环验真伪）。
4. **🟠 `L1_RESERVE` · RSS / IROS 2027 唯一幸存储备（1 项：`REF-07`）**：其余 11 项旧存量（`VAL-01`、`RUA-03`、`CA-02`、`BD-03`、`REF-01/03/04/05/08/09/10`）及 `BATCH-E` 之 `CHAIN-E2/E3` 已于 2026-12-13 经 0-GPU 三路查重与 CPU 零效应检验批量清退（`CHAIN-E1` 列 `REFRAME_HOLD` 不入账）；仅保留 `REF-07`（已建 `experiments/ref07_bimanual_phase_interlock/` 并落盘 `novelty_audit_log.json`，待 ICML 三主力收口后再按需跑 45m Tier-1 熔断），详见 [`2026-12-13_idea_pool_0gpu_triage.md`](audits/2026-12-13_idea_pool_0gpu_triage.md) 与 [`2026-12-13_0gpu_inventory_and_precheck_audit.md`](audits/2026-12-13_0gpu_inventory_and_precheck_audit.md)。
5. **⛔ L0 · 已止损 / 红队撤稿 / 0-GPU 预审清退冻结（共 54 项，覆盖 `FALS-01 ~ FALS-36`）**：`BD-01`, `BD-02`, `BD-03`, `BENCH-02`, `BENCH-03`, `BENCH-05`, `BENCH-06`, `BENCH-07`, `CA-01`, `CA-02`, `CA-03`, `FRONTIER-01`, `FRONTIER-02`, `FRONTIER-03`, `REF-01`, `REF-02`, `REF-03`, `REF-04`, `REF-05`, `REF-06`, `REF-08`, `REF-09`, `REF-10`, `RUA-01`, `RUA-02`, `RUA-03`, `VAL-01`, `VAL-02`, `VLA-01`, `VLA-02`, `VLA-03`, `VLA-04`, `VLA-05`, `VLA-06`, `W2-01`, `W2-02`, `W2-03`, `W2-04`, `W2-05`, `W2-06`, `W2-08`, `W2-09`, `W2-10`, `W2-12`, `W2-13`, `WILD-01`, `WILD-02`, `WILD-03`, `WILD-04`, `WILD-05`, `WILD-06`, `WILD-07`, `WILD-08`, `WILD-09`。

> 完整 59 条逐项核实指标、审计要点与处置方案见唯一事实源：[`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md) 与 [`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)。
