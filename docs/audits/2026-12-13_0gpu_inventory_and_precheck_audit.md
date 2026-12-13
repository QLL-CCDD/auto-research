> 🛡️ **[Auto-Research v4.0 0-GPU 法医预审与清盘总报告]** 本报告严格执行 `PLAYBOOK v4.0 §14`、`G1–G32` 与 `P-Accept v3.0`（ICML 2027 / RSS 2027 / IROS 2027 双轨矩阵），全程消耗 **`0.0 s` GPU 算力**。所有引用 arXiv 编号均经 `export.arxiv.org/api/query` 官方 API 批量校验（80 篇查验通过 76 篇，现场剔除 4 处检索摘要错配编号）。

# 2026-12-13 存量 Idea 与候选池 0-GPU 三路去壳防撞车与五问生死筛法医预审报告

## 零、核心结论速览（冷水四问式诚实披露）

| 核查维度 | 本次 0-GPU 预审实测结论 |
|---|---|
| **Q1. 查重覆盖与三路方法论** | 对全部 **16 项**待评对象（12 项台账未死储备 + 1 项现役 `W2-14` 复核 + 3 项 `BATCH-E` 未淘汰新链条）实施**三路独立检索**：① 6 路零共享上下文独立 `research` 子代理（合计 **> 150 条** `search_web` 查询，全覆盖 `Q1_de_embodied` / `Q2_model_module` / `Q3_headline_paraphrase` / `Q4_openreview`）；② `P-Accept v3.0` 内置 **6 大顶会 12,560 篇真录用论文库**（`ICML 2026` 6,341 + `ICLR 2026` 5,351 + `RSS 2026` 210 + `CoRL 2025` 263 + `IROS 2025` 400 + `ICRA 2025` 398）离线 TF-IDF 横扫；③ arXiv 官方 API 逐条核验 80 个编号（76 通过 / 4 错配剔除）。 |
| **Q2. 淘汰与保留比例** | **12/12 项老储备全部清退为 `L0_STOPPED`**，**3/3 项 `BATCH-E` 候选链全部 0-GPU 否决（不建目录、不上卡）**；**仅 `W2-14 (ATGD)` 通过增量复核保持 `L1_STAGED`**，与正在重构的 `W2-07`（唯一 Main）和 `BENCH-01 ⊕ BENCH-04`（唯一 Position）共同构成全仓唯三高 ROI 现役主线。 |
| **Q3. 关键止损止血价值（Where Prior Audits Missed）** | 本次双路并集查重精准截获了早期单路审计（`A_l1pool.md`）漏掉的多枚致命撞车弹：例如曾被视为“头号黑马”的 **`REF-10`** 实际被 **`STEP` (`arXiv:2602.08245`, ICML 2026)** 与 **`WarmPrior` (`arXiv:2605.13959`)** 前后夹击；**`RUA-03`** 撞车 ICLR 2027 OpenReview **`CAPSULE`**；**`CA-02`** 被 **`2609.22587` + ICLR 2027 `#26172` + `2612.16123 (2026-12-10)`** 三面包夹；**`CHAIN-E1`** 现象与同态分岔解法双双撞车；**`CHAIN-E2`** 存在零阶锚定下的代数退化漏洞。单此次 0-GPU 筛查即避免至少 **35–60 小时 L40S 无效烧卡**。 |
| **Q4. 双轨顶会算力 ROI 建议** | 现阶段（距 `ICML 2027` 全文截稿约 40 天）严禁再从过时储备池“翻旧账凑数”；全部 L40S 算力与人力须 100% 锁死在 **`W2-07` 重构（Step 1–3）**、**`BENCH-01 ⊕ BENCH-04` 合并重构（远端 CPU）** 与 **`W2-14 (ATGD)` 30–60 分钟 Tier-1 探针**三条高 ROI 现役线上。 |

---

## 一、arXiv 官方 API 实测核验防伪声明（剔除 4 处错配编号）

通过 `https://export.arxiv.org/api/query?id_list=...` 对双路子代理返回的 80 个 arXiv ID 逐一反查真实标题与发布日期：
- **76 篇精确匹配**（100% 纳入下方碰撞矩阵）；
- **4 处检索摘要错配编号已当场剔除，严禁引用**：
  - `2603.25158`（实为 *Trace2Skill*，非 `RepairGate`）；
  - `2605.05045`（实为 *When Relations Break*，非 `The Propagation Field`）；
  - `2611.03109`（实为医学影像论文，非 `MARGIN`）；
  - `2611.21303`（实为藏文 OCR 论文，非 `DUET`）。

---

## 二、全量 16 项三路去壳查重 × 五问生死筛终局裁决总表

> 五问生死筛代号：`Q1` 平凡基线上界（Veto-1）｜`Q2` 禁用/饱和基准或人造退化（G22/G25）｜`Q3` 踩中 `FALS-01~36` 已知死胡同｜`Q4` 零效应/循环协议/统计或代数退化（G27–G30）｜`Q5` 双轨顶会（ICML / RSS / IROS）算力 ROI。

| # | 编号 | 候选课题简称 | 查重红绿灯 | 最核心已核实撞车/强近邻（双路 + P-Accept） | 五问生死筛致命死穴 | 终局裁决 |
|---:|---|---|---|---|---|---|
| 0 | **`W2-14`** | **ATGD**（流匹配非对称时间步梯度解耦） | 🟡 **YELLOW**（安全推进） | `LCF` (`2509.20952`), `Knowledge Insulation` (`2505.23705`), `REPA-E` (`2504.10483`); 近 60 天及 6 大顶会真录用库 **0 算子撞车** | 5/5 过关；唯一纪律：**放弃“首次发现低噪区伤编码器”宣称**，在 Tier-1/2 必测 `LCF`、`KI-style stop-grad`、`JiT`、`Min-SNR`，以真实 3D 闭环盲测裁决（防 `FALS-36`） | **🟢 `KEEP_ACTIVE` (`L1_STAGED`, 排 `P112`)** |
| 1 | **`VAL-01`** | 流形法向恢复力盲区 (`v-CTRC` + `TRS`) | 🔴 **RED** | `MSFM` (`2609.35454`, Push-T/Square 实测法向收缩!), `CDPs` (`2601.01003`, ICLR'26), `RACE` (`2611.05838`, 2026-11), ICML'26 `DualCOIL` | 双柱齐撞 `RED` + 已耗 34h L40S 实证触顶（`flow_vctrc_sep` +2.5pp $t=0.916$ n.s.、`P72` 真 RGB +0.84pp、`DRG` 剔稻草人后 `-0.64`，`FALS-15`） | **⛔ 淘汰 → `L0_STOPPED`** |
| 2 | **`REF-01`** | 离线评估流形法向恢复力盲区（源头 → `VAL-01`） | 🔴 **RED** | `RACE` (`2611.05838`), `2611.00283` (*Does Validation Loss Predict Real-Robot Success?*) | 已并入 `VAL-01` 且选模线在剔除 `mlp_iso_jac` 后负相关证伪（`FALS-15`） | **⛔ 淘汰 → `L0_STOPPED`** |
| 3 | **`RUA-03`** | `ContractRUA`（AST 物理契约后向切片微创修补） | 🔴 **RED** | ICLR'27 OpenReview **`CAPSULE`**（物理动作前拦截 + 源码热修补）, `OpenRUA` (`2610.02459`), `SafeHarness` (`2609.20822`), `SLICEMATE` (`2507.18957`) | `Q1` 致命 `Veto-1`（`run_pilot.py` Python 算出精确安全值塞 Prompt，5 行正则 0-LLM 等价）+ 键名 Bug 致基线假归零 + 自建玩具 `shift_clearance 4.17%` + RUA 板块 0/4 存活 | **⛔ 淘汰 → `L0_STOPPED`** |
| 4 | **`CA-02`** | `Pre-Contact Idle AoI Scheduling` | 🔴 **RED** | **`2609.22587`** (*React When You Need To*), ICLR'27 **`#26172`** (*When to Launch Inference*), **`2612.16123`** (*IGAC*, 2026-12-10), `AAC` (`2604.04161`), RSS'26 *Native Continuation* | 三面合围致命撞车 + 漏检 `gripper_only`（`Veto-1`）+ 强依赖人造重尾 GPU 延迟悬崖（高危踩 `FALS-33` 雷区） | **⛔ 淘汰 → `L0_STOPPED`** |
| 5 | **`BD-03`** | 共形安全护盾 18 篇法医审计 | 🟡 **YELLOW**（偏红） | **`2611.23685`** (*Measuring the Conservatism of Latent Safety Filters*), `SCOPE` (IROS'26 WS), `ACoFi` (`2604.18482`), `Fb-CP` (`2510.16376`), `2610.40922` | `Q2/Q5` 致命：Position 配额已锁死唯一一篇 `BENCH-01 ⊕ BENCH-04`（`Veto 8`）+ 自身唯一 7-DoF Panda 实测 `24.44% ± 33.01%` 且 `75.56%` 步数冻结无解法 | **⛔ 淘汰 → `L0_STOPPED`** |
| 6 | **`REF-03`** | 少步 Flow 离散夹爪-连续位姿频谱刚性失步 | 🔴 **RED** | OpenReview'26 **`OneRobo`**（1-step 臂部低频 DCT + 独立夹爪监督）, `FAFM` (`2606.20135`), `FreqFM` (`2609.10405`), `AM-VLA` | 三连撞车 + 前提被 `arXiv:2610.30735`（6 VLA+真机单步不跌）与仓内实测反证 + `Q1` 极易被单独夹爪步长/阈值击穿 | **⛔ 淘汰 → `L0_STOPPED`** |
| 7 | **`REF-04`** | 物理非对称不可逆悬崖与风险敏感 BC | 🟢 **GREEN**（偏黄） | `Rewind-IL` (`2604.16683`), `FIPER` (`2510.09459`), `Fail2Progress` (`2509.01746`), `FAIL-Detect` (`2503.08558`) | 虽查重最干净，但触发 **`Q3/Q1` 致命死穴**：离线成功演示中零单边悬崖梯度信号（靠仿真推翻则违背零特权离线设定），且直接实证衍生线 `WILD-03 (Anti-Demo)` 已在真 3D `Square` 惨跌 `-12.6 pp`（`FALS-08`） | **⛔ 淘汰 → `L0_STOPPED`** |
| 8 | **`REF-05`** | 动作分块与底层 PD/阻抗刚度-视域共振 | 🔴 **RED** | `Imp-ACT` (`2609.31225`), `CompVLA` (`2609.23614`), `Facet-0` (`2609.01596`), `CompliantVLA-adaptor` (`2601.15541`), `2610.16316`, `ImpedanceMimic` (`2611.19153`), ICML'26 *Mixture of Horizons* | 2026-09 爆发 6 篇围剿 + 紧邻 `W2-06 (FALS-25)` 已证实高频重规划 `h=3`（83.33%）轻松击穿时空重参数化（66.67%） | **⛔ 淘汰 → `L0_STOPPED`** |
| 9 | **`REF-07`** | 双臂协同非对称相位漂移与单臂物理堵转互锁 | 🟡 **YELLOW**（高危） | **`2610.26507`** (*Learn the Task, Not the Schedule*, 双臂非对称延迟/相位漂移), `PACE` (`2606.00537`), ICLR'26 `TwinVLA` & `RoboPARA`, `InterACT` (`2409.07914`) | `Q1/Q5` 致命：核心问题被 `2610.26507` 占坑；单臂堵转实时互锁面临 5 行高频重规划 `h=1/3`（`FALS-25`）与误差阈值联动降速（`if ||e_L||>eps: scale_vel_R`）的极强 `Veto-1` 平凡上界，不适合 ICML 2027 | **⛔ 淘汰 → `L0_STOPPED`** |
| 10 | **`REF-08`** | 稀疏 RL 切向过探索与法向零探索错位 | 🟡 **YELLOW**（较干净） | `LP-DS` (`2606.01151`, ICML'26), `APO` (`2610.04980`), `RetraQ` (OR), RSS'26 *Latent Policy Steering*, ICML'26 `iGRPO`, `DSRL` (`2506.15799`) | 虽查重较干净，但触发 **`Q3/Q1` 实证死刑**：其宿主 `VAL-02 (NSCS)` 已在真 3D `Can/Square` Off-Policy SAC 上全场垫底（`55.2%/34.4%`），被 10 行全空间动作残差 **`ResiP` (`72.9%/38.5%`)** 与 `DSRL` 全面击穿（`FALS-14`），且触及 `FALS-31` 单卡稀疏 Flow-RL 坍缩区 | **⛔ 淘汰 → `L0_STOPPED`** |
| 11 | **`REF-09`** | 跨任务混合训练隐性视觉前缀相位干涉 | 🔴 **RED** | **ICLR'26 真录用** *Residual Feature Integration is Sufficient to Prevent Negative Transfer* (`sim=0.390`), `HiMoE-VLA` (`2512.05693`), `CORAL` (`2603.09298`), `ShareVLA`, `CORE-MTL` (`2606.02221`) | 极度拥挤红海 + 视觉板块全仓 `0/8` 存活 + 强语言条件 VLA（$\pi_{0.5}$）$t=0$ 文本已破前缀对称 + 多任务两两混训网格远超单卡 L40S 算力 ROI | **⛔ 淘汰 → `L0_STOPPED`** |
| 12 | **`REF-10`** | 历史动作初始化流匹配 (`A2A`) 接触回撤惰性死锁与混合先验重置 | 🔴/🟡 **高危双夹击** | **`STEP` (`2602.08245`, ICML 2026: warm-start 死锁 + 速度感知扰动注入!)**, **`WarmPrior` (`2605.13959`, 历史动作+高斯时序先验!)**, `A2A` (`2602.07322`, RSS 2026), OpenReview'26 *Marginal-Aligned Warm Starts* | **关键止血发现**：先前单路审计漏掉了 `STEP` 与 `WarmPrior`！静态混合先验撞死 `WarmPrior`，停滞检测注入扰动破死锁撞死 `STEP`，且面临“停滞硬切 `Gaussian-FM K=2`”平凡 `Veto-1` + 复现三篇强基线耗时远超当前窗口 ROI | **⛔ 淘汰 → `L0_STOPPED`** |
| 13 | **`CHAIN-E1`** | `WITHIN-STATE-SAFETY-ADV`（同态候选动作块安全优势选块） | 🔴 **RED** | **`2611.29553`** (*Detecting Is Not Choosing*, 现象 100% 撞车), NeurIPS/OR *What Makes Experience Useful for VLA Post-Training?*（同态分岔消除 state-only shortcut 解法撞车）, `GAVE` (OR `Mar13jaBrq`), `VLA-ATTC` (`2605.01194`), `SRR` (`2505.15710`), ICML'26 *Advantage Collapse in GRPO* | 现象 + 数据采样 + 相对排序头三端撞车，且 NeurIPS 文已预警 within-state 排序涨但闭环 SR 增益微弱（`Veto-4/5`） | **⛔ 0-GPU 否决（不入台账/不建目录）** |
| 14 | **`CHAIN-E2`** | `SILENT-OOD-TANGENT-ANCHOR`（持续微调切空间一阶差分防 OOD 遗忘） | 🔴/🟡 **高危偏红** | **`2611.31511`** (*Near-Zero Forgetting Is Not Enough*, 现象 100% 撞车), `RobustVLA` (`2511.01331`), `Info-VLA` (`2603.13335`), `Don't Blind Your VLA` (`2510.25616`), `ACR` (`2410.07110`), RSS'26 *Towards Long-Lived Robots* | **`Q4/Q1` 代数退化死穴**：标准 ER 已钉死零阶 $v_\theta(o_i)\approx v_{\theta_0}(o_i)$，此时一阶差分锚定代数上几乎等价于常规 **`DER++ + 数据增强`**（及 1 行 `WiSE-FT`）；用同分布扰动 $\mathcal{T}$ 训再测 OOD 极易循环自证（`G27`） | **⛔ 0-GPU 否决（不入台账/不建目录）** |
| 15 | **`CHAIN-E3`** | `CHORD-ARC-RECOVERY-SURGERY`（非专家演示相位锚点弦弧单调性清洗） | 🟡 **YELLOW**（偏红） | **`ReTVL` (`2606.24633`, 切失误留恢复)**, **`CuraEval` (`2610.38221`, 专审 RoboMimic-MH 过滤启发式)**, `SCIZOR` (`2505.22626`), `2605.01544` (PSD 过滤), `CUPID` (`2506.19121`), `Demo-SCORE` (`2503.03707`), `DemInf` (`2502.08623`) | **`Q1/Q5` 反清晰度税与泛化受限**：强依赖显式夹爪跳变分段 + 经典运动学弦弧比启发式，无法泛化至无夹爪连续接触任务；硬切滑窗损样本或造接缝瞬移；RoboMimic-MH 过滤赛道已极度拥挤，难过 ICML 2027 门槛 | **⛔ 0-GPU 否决（不入台账/不建目录）** |

---

## 三、全仓清盘后唯一高 ROI 现役主线与双轨投递路线图

清盘 12 项历史老储备并 0-GPU 拦截 3 项 `BATCH-E` 候选链后，全仓 59 条台账彻底去冗余，资源 100% 集中于以下 **3 条经 v4.0 门禁核验的高 ROI 现役线**：

1. **`W2-07`（`L3_REWORK` · `ICML 2027 Main Track` 唯一已验证重构主力）**：
   - 严格沿 [`docs/handoff/2026-12-13_w207_rebuild_task_guide.md`](../handoff/2026-12-13_w207_rebuild_task_guide.md) 推进 Step 1–3（正面界定 `arXiv:2609.34599`，验证 `max_steps=200`、`.sum()` KL、公平调参 `LoRA alpha=rank` 3 档 LR 与 3-seed 收敛），完成后过 `audit_preflight.py`（`0 ERROR`）→ 独立双盲红队（G17）→ `P-Accept`（G31/G32）。
2. **`BENCH-01 ⊕ BENCH-04`（`L3_REWORK` · `ICML 2027 Position Track` 唯一合并重构主力，0-GPU 远端 CPU）**：
   - 严格沿 [`docs/handoff/2026-12-13_position_merged_rebuild_task_guide.md`](../handoff/2026-12-13_position_merged_rebuild_task_guide.md) 推进 Gate P0–P2（完美代理去衰减蒙特卡洛零分布、全量无删减面板与 6 处公式/评分卡修复、彻底剔除 `RoboDojo`）。
3. **`W2-14 (ATGD)`（`L1_STAGED` · `ICML 2027 Main Track` 唯一新上卡候补，排 `P112`）**：
   - 本次增量双路查重 + `P-Accept` 6 大顶会 12,560 篇真录用库横扫均确认 **0 算子直接撞车**，且 `novelty_audit_log.json` 已合规落盘（7 篇引用 arXiv ID 经官方 API 100% 核实）。
   - **执行纪律**：Tier-1 仅耗 30–60 分钟 L40S，必须以真实 3D 闭环盲测而非梯度方差/训练 MSE 裁决（吸取 `W2-13 FALS-36` 教训），并正面引用对比 `LCF (2509.20952)` 与 `Knowledge Insulation (2505.23705)`。
4. **关于 `RSS 2027 / IROS 2027` 具身旗舰轨储备策略**：
   - 严禁从已淘汰的旧储备池中复活任何 `L0_STOPPED` 条目；待 `ICML 2027` 冲刺收口后，若需面向 `RSS 2027 / IROS 2027` 开辟物理接触/闭环控制/系统部署新线，须从零执行 v4.0 Stage N0 双路去壳查重 + `P-Accept search-peers --venue RSS/IROS` 与五问生死筛后再立项。
