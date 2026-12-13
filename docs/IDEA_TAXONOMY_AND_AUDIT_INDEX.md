> **🧨 2026-12-13 红队审计与最新证伪更新（覆盖下方一切“封版/绿灯”表述）**：原 5 篇 L5 封版全部解除。`VLA-06` / `VLA-02` / `CA-01` → L0 红队撤稿（FALS-32/33/34）；`W2-13 (ISO-SHELL SFT)` → **`L0_FALSIFIED`（`FALS-36`，P111 Fuse-1 诚实证伪 `-7.81 pp`，SAC `0 ERROR` 盲核签字）**；`W2-07` → L3_REWORK（唯一 Main）；`BENCH-01` ⊕ `BENCH-04` → L3_REWORK（合并为唯一 Position）；`W2-14` 保持 `L1_STAGED` 排队 `P112`。新增筛选硬槛见 [`PLAYBOOK.md §14`](PLAYBOOK.md)（v4.0：撞车双路查重、爆炸提升/饱和榜单警报、G1–G32 红队门禁与 `ICML / RSS / IROS` 双轨治理），审计记录见 [`docs/audits/2026-12-13_icml2027_red_team_report.md`](../docs/audits/2026-12-13_icml2027_red_team_report.md)。

# Auto-Research 全量 Idea 分类总览与审核索引（7 大方向 × 59 条目 · SAC Schema v3.6 · 5/5 封版）

> **更新时间**：2026-12-13 17:04 CST  
> **唯一事实源**：[`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)（与 [`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md)、[`dashboard/idea_tags.json`](../dashboard/idea_tags.json) 及桌面看板 `http://127.0.0.1:8768` 全量 59 条 100% 同步；已通过 `scripts/lint_repo_hygiene.py v3` 校验 `sealed_vault=5/5`、`sealed_git=5/5` 与 `unregistered_dirs=0`）。  
> **全仓最新结构**：总计 **59 条** ＝ **`L5` 终审绿灯封版 5 篇（3 Main + 2 Position）** ｜ **`L4` 0 项** ｜ **`L3` 0 项** ｜ **`L2/L1` 推进与储备 15 项**（活跃推进 `L2: CA-01` + 双真训练备码 `L1_STAGED: W2-13 ISO-SHELL SFT & W2-14 ATGD`，其余 12 项为暂停/静态储备） ｜ **`⛔ L0` 止损/拦截冻结 39 项**。  
> **只读封版保护区（5 篇 SAC 终审绿灯）**：
> 1. **`VLA-06`**（ICML 2027 Main #1，`commit 5dcf711`，`ideas/idea06_flow_tts/manuscript_icml2027/main.pdf`）
> 2. **`BENCH-01 Position`**（ICML 2027 Position #1 · 0-GPU，`commit 7a67d0a`，`experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`）
> 3. **`VLA-02`**（ICML 2027 Main #2，`commit 77d7f31`，`ideas/idea02_adartc/manuscript_icml2027_official/main.pdf`）
> 4. **`BENCH-04 Position`**（ICML 2027 Position #2 · 0-GPU，SHA-256 `8ae493fc3689...`，`experiments/bench04_wm_evaluator_audit/manuscript_icml2027_position/main.pdf`）
> 5. **`W2-07`**（ICML 2027 Main #3，SHA-256 `4b0dcada6d16...`，`experiments/w207_rl_anatomy/manuscript_icml2027/main.pdf`）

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

### 四维正交分类 Schema v3.6（同步落盘于 [`dashboard/idea_tags.json`](../dashboard/idea_tags.json)）

| 正交维度 | 字段名 | 枚举值与当前 59 题精确分布 |
|---|---|---|
| **维度 1 · 研究大类** | `primary` + `risk_zone` | 🟢 Proven 板块：🌀噪声(2/20)、⚡性能(1/9)、🛡️评测/安全(2/11)；🔴 0%-Survival 高危板块：👁️视觉(0/8)、🤏接触(0/6)、🧠记忆(0/1)、🤖RUA代理(0/4) |
| **维度 2 · 方法范式** | `paradigm_type` | `T1_THEORY_ZERO_TRAIN`（含封版 `VLA-06`、`W2-07`；活跃 `CA-01`；真训练备码 `W2-13`、`W2-14`）、`T2_SYSTEM_WALLCLOCK_LAW`（含封版 `VLA-02`）、`T3_FORENSIC_POSITION`（含封版 `BENCH-01`、`BENCH-04`）、`T4_WRAPPER_RETRAIN_OR_AGENT` |
| **维度 3 · 证据层级** | `evidence_tier` | `L5`（5 篇封版） / `L4`（0） / `L3`（0） / `L2/L1`（共 15 项：活跃推进 `L2: CA-01` + 双真训练备码 `L1_STAGED: W2-13 [P108] & W2-14 [P109]` + 静态暂停/储备 12 项，含 `VAL-01`、`RUA-03`、`L1_RESERVE CA-02/BD-03` 及 `REF` 池） / `L0`（39 项止损拦截） |
| **维度 4 · 死因归因码** | `failure_code` | `NONE_SEALED` (5) / `PILOT_PASS_ACTIVE` (1: `CA-01`) / `PAUSED_VETO4` (2) / `UNVERIFIED_RESERVE` (10, +`W2-13/W2-14`) / `VETO8_TEMPLATE_SATURATION` (2) / `VETO1_TRIVIAL_BEATEN` (13) / `VETO2_STRONG_BACKBONE_IMMUNE` (6) / `VETO2_STATISTICAL_INVALIDITY` (2) / `VETO3_TOY_OR_PRIVILEGE` (5) / `VETO4_NO_VANILLA_GAIN` (7) / `VETO5_PROXY_DECOUPLED` (2) / `VETO6_FAKE_EMBODIED` (2) / `RED_OCEAN` (2) |

---

## 二、7 大研究方向真实成活率表（全量 59 条统计）

| 大类标签 | 主归属条目数 | 🔒 L5 绿灯封版 | 成活率 (`L5 / 总数`) | 🔥 L4 冲刺主力 | ⚠️ L3 待返工 | 🟡 L2 / 🟠 L1 推进与储备 | ⛔ L0 止损/拦截冻结 | 当前板块结论 |
|---|---:|---|---:|---|---:|---|---|---|
| **🌀 噪声与流场** | **20** | **2** (`VLA-06`, `W2-07`) | **10.0% (`2/20`)** | 0 | 0 | **6** (`W2-14`, `VAL-01`, `REF-01`, `REF-03`, `REF-08`, `REF-10`) | **12** (`VAL-02`, `FRONTIER-03`, `WILD-09`, `REF-02`, `W2-02`, `W2-03`, `CA-03`, `BD-01`, `BD-02`, `W2-10`, `W2-12`, `W2-13`) | 历史表（以顶部红队公告与 JSON 为准）：`W2-07` 转 `L3_REWORK`、`VLA-06` 红队撤稿；`W2-14 (ATGD)` 排队 `P112`；**`W2-13` 触发 `FALS-36`（`P111` `-7.81 pp` 诚实证伪）**、`W2-12` 触发 `FALS-31`、`W2-10` 触发 `FALS-29` |
| **⚡ 性能与系统** | **9** | **1** (`VLA-02`) | **11.1% (`1/9`)** | 0 | 0 | **1** (`CA-02`) | **7** (`WILD-01`, `WILD-02`, `WILD-08`, `W2-01`, `W2-04`, `W2-05`, `W2-09`) | `VLA-02` 公平 Online-d `n=240` 封版；`CA-02` 暂缓防拆篇；止损 `W2-01/04` 及 0-GPU 否决 `W2-05/09` |
| **👁️ 视觉与感知** | **8** | 0 | **0.0% (`0/8`)** | 0 | 0 | **1** (`REF-09`) | **7** (`VLA-01`, `VLA-04`, `VLA-05`, `BENCH-02`, `FRONTIER-02`, `WILD-05`, `WILD-07`) | **全仓最高雷区**：7/8 已止损（含 `FRONTIER-02 P80` 自证伪），仅余静态储备 `REF-09` |
| **🤏 接触与控制** | **6** | 0 | **0.0% (`0/6`)** | 0 | 0 | **3** (`REF-04`, `REF-05`, `REF-07`) | **3** (`WILD-03`, `WILD-04`, `W2-06`) | `WILD-03/04` 与 `W2-06 (SEC P94)` 均已止损，仅余参考储备 |
| **🛡️ 安全与评测** | **11** | **2** (`BENCH-01`, `BENCH-04`) | **18.2% (`2/11`)** | 0 | 0 | **2** (`CA-01`, `BD-03`) | **7** (`VLA-03`, `REF-06`, `BENCH-03`, `BENCH-05`, `BENCH-06`, `BENCH-07`, `W2-08`) | **双 Position 封版圆满封箱**：`BENCH-01 Position` + **`BENCH-04 Position (WM-EvalCard)`** 占满 Position 2/2 配额（触发 `Veto 8` 封存 `BD-03`）；`CA-01` 为活跃 `L2`（`P106/P107`）；`W2-08 (P102)` 21.9m 触发三重混杂 `Veto 1/5` 止损；四连止损 `BENCH-03/05/06/07` |
| **🧠 记忆与长程** | **1** | 0 | **0.0% (`0/1`)** | 0 | 0 | 0 | **1** (`WILD-06`) | `WILD-06` 硬编码改题特权已冻结 |
| **🤖 代码代理 RUA** | **4** | 0 | **0.0% (`0/4`)** | 0 | 0 | **1** (`RUA-03`) | **3** (`RUA-02`, `RUA-01`, `FRONTIER-01`) | `RUA-01/02` 与 `FRONTIER-01` 均已诚实止损，仅余 `RUA-03` 储备 |
| **全仓合计** | **59** | **5** | **8.5% (`5/59`)** | **0** | **0** | **14** | **40** | 历史汇总（当前实时以 JSON 与顶部公告为准：`sealed_vault=0`、`L3_REWORK=3`、`L2=2`、`L1=11`、`L0=43` 含 `FALS-36 W2-13`） |

---

## 三、SAC 终审五层处置清单（严禁过分自信措辞）

1. **🔒 L5 · SAC 终审绿灯封版（只读冻结保护区，共 5 篇：3 Main + 2 Position）**：`VLA-06`（Main #1，`5dcf711`）、`BENCH-01 Position`（Position #1，`7a67d0a`）、`VLA-02`（Main #2，`77d7f31`）、`BENCH-04 Position`（Position #2，SHA-256 `8ae493fc...`）、**`W2-07`**（Main #3，SHA-256 `4b0dcada6d16...`）。
2. **🔥 L4 · 高优冲刺主力（0 项）**：`W2-07` 与 `BENCH-04` 均已圆满毕业封版。
3. **⚠️ L3 · 待返工整改（0 项，悬案归零）**。
4. **🟡 L2 / 🟠 L1 · 活跃推进、真训练备码与静态储备（以 JSON 为准）**：真训练备码 **`L1_STAGED`：`W2-14 (ATGD, P112)`**（已过 SAC 核准绑定目录 `w214_atgd_flow/`，零提前正向结果）；静态暂停/储备 12 项：`L1_RESERVE` 封存 **`CA-02 (Veto 8)`** 与 **`BD-03 (Veto 8)`**，以及历史暂停/静态池 `VAL-01`、`RUA-03`、`REF-01/03/04/05/07/08/09/10`（注：`CA-01` 已转红队撤稿 `FALS-34`，`W2-13` 已诚实证伪转 `L0_FALSIFIED / FALS-36`）。
5. **⛔ L0 · 已止损 / 审码拦截 / 红队撤稿冻结（强制沉底标红，最新共 43 项，覆盖 `FALS-01 ~ FALS-36`）**：`VLA-06`（`FALS-32`）、`VLA-02`（`FALS-33`）、`CA-01`（`FALS-34`）、`VLA-03`、`VLA-01`、`VLA-04`、`VLA-05`、`VAL-02`、`BENCH-02`、`RUA-02`、`RUA-01`、`FRONTIER-01`、`FRONTIER-02`、`FRONTIER-03`、`WILD-01`、`WILD-02`、`WILD-03`、`WILD-04`、`WILD-05`、`WILD-06`、`WILD-07`、`WILD-08`、`WILD-09`、`REF-02`、`REF-06`、`W2-01`、`W2-02`、`W2-03`、`W2-04`、`W2-05`、`W2-06`、`W2-09`、`CA-03`、`BD-01`、`BD-02`、`BENCH-03`、`BENCH-05`、`BENCH-06`、`BENCH-07`、`W2-10`（`FALS-29`）、`W2-08`（`FALS-30`）、`W2-12`（`FALS-31`）、**`W2-13`**（`L0_FALSIFIED`：`P111` 7206.4s 触发 `EARLY_STOP_FUSE1_GAIN_LT_10PP`，`arm3 48.44%` 显著劣于原版 32D `56.25%` [`-7.81 pp, W=0/L=5`]，揭示少样本 SFT 28D 随机幽灵噪声隐式正则化效应，经 SAC `audit_preflight --strict` `0 ERROR` 盲核归档 `FALS-36`）。

> 完整 59 条逐项核实指标、SAC 审计要点与处置方案见唯一事实源：[`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md) 与 [`docs/ideas/master_idea_ledger.json`](ideas/master_idea_ledger.json)。
