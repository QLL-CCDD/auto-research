# BATCH-B 专项调研报告（v4.0）：ICRA 2026 + IROS 2026 + Humanoids 2026 纯机器人核心顶会

> **批次编号**：`BATCH-B v4.0`（独立落盘防并发写冲突；未修改 `docs/literature/survey_ledger.json` 与 `master_idea_ledger.json`）  
> **调研时间**：`2026-12-13 CST`  
> **覆盖顶会（本仓此前 0 覆盖纯机器人硬件/控制核心空白区）**：
> 1. **ICRA 2026**（维也纳，2026.06）：Best Conference Paper / Best Manipulation & Locomotion / Finalists 及双臂约束扩散、认证变阻抗、视触对称力先验与闭环动作块纠偏；
> 2. **IROS 2026**（匹兹堡，2026.10）：Best Paper / Best Student Paper / Best Mobile Manipulation 及双臂等变策略、亚毫米触觉装配、历史初始化流与延迟补偿闭环；
> 3. **Humanoids 2026**（圣克拉拉，2026.12.06–12.09 刚闭幕）：部署前 Sim2Real 动力学门控、未知负载全身 MPC、双臂-双足重箱多接触搬运、变阻抗自改进与双臂规划-执行桥接。  
> **目标出口定位**：重点为 **具身旗舰 `RSS 2027`**（8 页正文，双盲，看重原创物理/控制/学习机制）与 **`IROS 2027`**（IEEE `ieeeconf.cls` 双栏 6–8 页含参考文献 + 1–3 分钟高质量闭环仿真/系统视频，看重完整系统闭环与工程复现）储备高成活率真实学习课题，兼顾跨架构机理强的 **`ICML 2027`**。  
> **去重与防伪核验声明**：
> - 前置已只读核对 `AGENTS.md`、`docs/FALSIFICATION_LESSONS.md`（重点复盘 `FALS-25 / 31 / 33 / 36`）、`docs/literature/survey_ledger.json`（50 篇）及同批次 `BATCH-A / D / E`，16 篇代表作 **0 重复**；
> - 全部 16 篇论文均经 **arXiv Official API** 逐篇核实真实标题、作者、发布时间与官方录用 `comment`（并主动剔除了检索摘要误标会议的 `2609.31225 Imp-ACT` [实为 ICRA 2027 在投] 与错号 `2609.00693`）；
> - 全部 3 条候选课题均已完成 **Q1–Q4 去壳查重** 与本地 0-Token **`P-Accept search-peers`** 真录用库扫描（覆盖 `RSS 2026`、`IROS 2025`、`ICRA 2025` 及 `ICML 2026`），严禁自评孤立绝对准入分；全线禁用 `RoboDojo`，配置 `L40S 48GB` FP32 真实学习方案（严守 `FALS-31` 参数自由度上限，预期诚实净增益 `+5 ~ +15 pp`）。

---

## 零、冷水四问披露表（BATCH-B 候选课题前置风险与失效边界总览）

> 遵循 `auto-research v4.0` 治理红线，本调研批次在推荐任何课题进入 Tier-1 上卡前，先行置顶披露 3 条候选课题的**满配真基线门槛、分辨区基准定位、预期失效边界（Where It Fails）与最小切片统计底线**；不作任何未实测的“高分承诺”。

| 披露维度 | `CHAIN-B1` (`COOP-REL-COMPLIANCE`)<br>双臂绝对-相对认证柔顺残差 | `CHAIN-B2` (`CONTACT-SMITH-DELAY`)<br>接触感知潜空间史密斯预估与滞后适配 | `CHAIN-B3` (`PRE-DEPLOY-INV-GATE`)<br>无 Critic 流策略部署前动力学门控与可逆适配 |
|---|---|---|---|
| **Q1. 满配真基线净增益门槛** | 相对 $\max(\text{Frozen Base},\ \text{低刚度 PD},\ \text{静态绝对硬/相对软 CTS 阻抗},\ \text{非结构化 ResiP})$ 闭环 Task-SR 与 Safe-SR 净增益目标 **`+6 ~ +14 pp`**（Tier-1 止损门 `>= +5.0 pp` 且无过力恶化） | 相对 $\max(\text{Vanilla},\ \text{Live-EMA}+h{=}3,\ \text{运动学 EKF 史密斯},\ \text{盲延迟域随机化},\ \text{A2C2 风格黑盒校正头})$ 在变延迟+执行器滞后区间净增益目标 **`+6 ~ +15 pp`**（Tier-1 止损门 `>= +5.0 pp`） | 门控阶段：部署前预测失配风险 Spearman $\rho \ge 0.70$ 且显著击败 `PEA 单轴探针` 与 `零延迟状态误差基线`；适配阶段：相对 $\max(\text{Frozen Base},\ \text{加法残差微调},\ \text{全局增益标定})$ 净增益 **`+6 ~ +14 pp`** |
| **Q2. 榜单余量与单骨干拆解规划** | 锁定 `25%–75%` 黄金分辨区：`RoboTwin 2.0 Hard` 双臂紧接触子集（`dual_bottles_pick_hard`, `blocks_stack_hard`, `handover_block`）+ `RoboMimic Transport`；单骨干独立报 `DP-Bimanual` 与 `π0.5/ACT` 的 `n / W-L / Holm-p / 95% CI` | 锁定 `25%–75%` 黄金分辨区：`ManiSkill3`（`PegInsertionSide-v1`, `PlugCharger-v1`, `PushCube-Dynamic`）+ `MetaWorld-MT50` 动态接触子集（注入真实 40–160ms 异步延迟 + 执行器一阶滞后/库仑摩擦）；按延迟档与骨干独立拆表 | 锁定 `25%–75%` 黄金分辨区：`ManiSkill3` & `MetaWorld-MT50` & `RoboMimic Square` 多轴动力学偏移套件（负载 0.5×–2.5×、摩擦 0.3×–2.0×、刚度/阻尼 0.4×–1.8×）；每个偏移轴独立报 `n / W-L / 95% CI`，绝不与饱和套件混池 |
| **Q3. 预期失效边界（Where It Fails）** | ① **纯自由空间/无闭链耦合双臂任务**（如两臂各抓各的互不接触，预期增益 `~0 pp`，仅作非劣效护栏）；② **初始视觉抓取彻底漏抓**（未建立双臂闭链时残差模块不激活）；③ **极度柔顺织物/绳索大变形**（内部张力难以由两臂刚体位置残差唯一观测） | ① **纯准静态慢速抓放（零外部动态/低刚度桌面）**：延迟本身不诱发相移振荡（`VLALagBench` 准静态区），预期与 `Vanilla` 持平（须严守非劣效 `> -1.5 pp`）；② **延迟超过完整动作块长度（$\tau > H$）**：信息断流，局部潜状态预估退化；③ **不可观测视觉遮挡突袭**（非本体可辨识延迟问题） | ① **纯视觉外观 OOD（光照/背景/新物体类别）**：非动力学失配，逆动力学残差不报警，明确划出宣称域；② **执行器物理饱和极限外**（如超重负载超出电机最大力矩，可逆动作适配无法突破物理力矩上限）；③ **目标环境 0 条遥操作/安全探索轨迹**（冷启动无法标定共形分位数） |
| **Q4. 最小切片样本量与统计底线** | 单任务/单切片评估 `n >= 64` 严格独立初始态（禁止 `% len(inits)` 伪重复），跨 3 seeds 训练与 CRN 配对测试，不一致对 `W + L >= 10`，多任务汇总用 Task-Clustered Bootstrap 95% CI | 每档延迟×执行器失配切片 `n >= 64` 独立 CRN 局，跨 3 seeds；失败局若超时率 `> 70%` 强制补测 `2× max_steps` 排除 `FALS-33` 步数截断混杂 | 门控相关性评测要求 `N >= 12` 组非退化动力学配置点（剔除 `SR=0%` 崩溃点后仍显著）；适配闭环每偏移轴 `n >= 64` 独立局，3 seeds |

---

## 一、2026 机器人三会在物理接触与系统闭环上的四大真实痛点

相比于 NeurIPS / ICLR / CoRL 围绕大参数 VLA 扩展律与海量示教预训练的叙事，2026 年三大纯机器人硬件与控制顶会——**ICRA 2026（维也纳）**、**IROS 2026（匹兹堡）** 与刚刚闭幕的 **Humanoids 2026（圣克拉拉，2026.12）**——把镜头推回到了真机与高保真物理引擎中最刺痛的“最后一厘米”工程与物理现实。综合 16 篇核验代表作及三会核心专题，当前具身操作存在 **4 道真实痛点**：

### 1.1 痛点一：双臂闭链协同中的“绝对负载跟踪 vs 相对内力对抗”刚度悖论
- **三会证据**：ICRA 2026 的 `ADCS` (`2505.13667`) 指出高维双臂协同必须同时满足相对位姿等式与表面不等式约束，但基于 Langevin 重采样的能量扩散推理沉重且强依赖已知物体 SDF；IROS 2026 的 `EquiBim` (`2603.08541`) 用左右对称群等变显著提升双臂数据效率，却未处理闭链接触后的力对抗；Humanoids 2026 的 `Bridging Planning & Execution` (`2611.12409`) 与 `Pivot-Walking` (`2611.33828`) 揭示双臂/全身协同搬运重物时，轻微的左右臂轨迹错位或相位偏差会立刻在物体内部积累破坏性挤压/撕裂内力（Internal Squeeze/Tear Wrench）或诱发整机倾覆。
- **核心未解断层**：主流双臂视觉策略（ACT / Diffusion / Flow VLA）将左右臂当作独立关节/末端块预测；若用经典控制全局调软 PD 刚度虽可卸掉内力，却会导致搬运绝对轨迹下坠或插装失准。**亟需在冻结/预训练视觉策略之上，学习无外接力传感器的“绝对高刚度 + 相对认证动态柔顺”低维解耦控制层。**

### 1.2 痛点二：控制延迟 × 执行器动力学滞后 × 非光滑接触的“三重相移振荡悬崖”
- **三会证据**：ICRA 2026 的 `DCDP` (`2603.01953`) 与 IROS 2026 的 `Temporal Policy` (`2607.29482`) 证实标准动作块策略（Action Chunking）在动态环境与推理延迟下存在严重的开环响应滞后；IROS 2026 硬件代表作 `LunaDrive` (`2609.21818`) 与 `SteadyTray` (`2603.10306`) 进一步揭示，真机闭环中**计算推理延迟、通信抖动与执行器滞后/齿隙/电流环延迟串联叠加**，在接触边沿或高速交互下诱发极限环振荡；IROS 2026 的 `LfDI` (`2610.17298`) 亦证明人类干预延迟会系统性毒化模仿学习的避错边界。
- **核心未解断层**：结合本仓 `FALS-25`（`SEC` 被 3 行 `Live-EMA + h=3` 击败）教训，简单平滑滤波反而加剧相位滞后，而经典线性 EKF / Smith Predictor 在**非光滑刚体接触瞬间（速度突变归零）会发生致命穿墙外推错误**；宽区间盲目 Delay Randomization（如 `2610.32277`）又因缺乏在线延迟辨识而付出严重“保守性水床代价”。

### 1.3 痛点三：精密接触装配对昂贵/易损触觉皮肤与 F/T 传感器的重度绑定
- **三会证据**：ICRA 2026 的 `Symmetry-Aware Fusion` (`2602.13689`，TacSL 96.59%)、`Reactive Slip Control` (`2602.16127`，PzE+PzR 亚 50ms 反射)、IROS 2026 的 `From Reach to Insert` (`2605.04649`，0.05mm 间隙 67% 且降峰力 60%) 与 Humanoids 2026 的 `OmniVIC` (`2510.17150`) 共同证明：**接触力反馈与变阻抗是攻克亚毫米装配与防过力损坏的刚需**。
- **核心未解断层**：上述方案高度绑定特定型号 GelSight/TacSL 光学触觉皮肤、压电阵列或腕部六维力传感器，一旦更换指垫、皮肤磨损或部署在无 F/T 传感器的标准机械臂与公开 3D 基准（`ManiSkill3` / `RoboTwin` / `RoboMimic`）上即难以零样本迁移；如何借**零特权本体“指令-实测跟踪残差”**与**正定对称（SPD）/李雅普诺夫认证流形**实现硬件解耦的柔顺控制（呼应 ICRA 2026 `C-GMS` `2511.16330`），仍是显著空白。

### 1.4 痛点四：Sim2Real 部署前的“动力学失配盲飞”与重训高昂成本
- **三会证据**：Humanoids 2026 的 `Safety-Gated Sim-to-Real (SG-SR)` (`2507.06111`) 尖锐指出域随机化（DR）无法回答“当前策略能否安全运行在这台真实机器人上”，并提出用 10 条无奖低速遥操作检验 Critic 集成方差；同会 `Adaptive Whole-Body MPC` (`2610.12972`) 与 `Pivot-Walking` (`2611.33828`，真机 5/5 次因开环无物体状态反馈触发底盘倾角急停) 则暴露了未知负载与接触摩擦漂移对开环/固定策略的破坏；IROS 2026 最佳学生论文 `Flatness-Preserving Residual Learning` (`2607.12275`) 示范了**仅 30 秒真实动力学数据 + 结构保持低维残差**即可在 5ms 闭环内追平 NMPC。
- **核心未解断层**：`SG-SR` 强依赖 RL Critic 集成，对当前主流**无 Critic 的预训练模仿/扩散/流操作策略**完全失效，且拦截失配后只能退回仿真盲目扩域重训；如何利用 5–10 条无奖安全交互轨迹，为任意预训练视觉策略同时提供**部署前动力学失配共形门控**与**免仿真重训的低秩/可逆执行器快速适配**，具备极强跨会通用价值。

---

## 二、ICRA 2026 + IROS 2026 + Humanoids 2026 核验代表作总表（共 16 篇）

> **核验声明**：以下 **16 篇**（ICRA 2026 **6 篇** + IROS 2026 **5 篇** + Humanoids 2026 **5 篇**）全部经 **arXiv Official API** 逐篇核实真实标题、作者、发布日期与录用注释（核验快照存证于本次调研会话 scratch 校验文件），与本仓既有文献台账及 `BATCH-A/D/E` **0 重复**。

### 2.1 ICRA 2026（维也纳，6 篇）

| 编号 | 会议与荣誉 | 论文标题、作者与核验链接 | 核心机制与实测结论 | 物理失效条件与算法洞见 |
|---|---|---|---|---|
| **BATCH-B-01** | **ICRA 2026**<br>*(Best Conference Paper & Best Planning and Control)* | **Symskill: Symbol and Skill Co-Invention for Data-Efficient and Reactive Long-Horizon Manipulation**<br>Yifei Simon Shao, Yuchen Zheng, Sunan Sun, Pratik Chaudhari, Vijay Kumar, Nadia Figueroa (UPenn)<br>[arXiv:2510.01661](https://arxiv.org/abs/2510.01661) | 从无标注、未分段演示中联合学习符号谓词、算子与目标导向技能；在线用符号规划器实时重组技能并在运动/符号双层恢复，配合柔顺控制器在真机 Franka 上仅 5 分钟玩耍数据完成 12 步长程任务（RoboCasa 12 任务 85%）。 | **失效条件**：依赖离散符号谓词对接触状态的可分性，面对亚毫米连续力平衡或无明显视觉跳变的卡死微滑易出现符号误判。<br>**算法洞见**：证明“结构化低层技能+在线重组合+底层柔顺”比单块大 VLA 在动态干扰恢复上更具样本效率与工程可控性。 |
| **BATCH-B-02** | **ICRA 2026**<br>*(Best Paper on Robot Manipulation and Locomotion)* | **OmniRetarget: Interaction-Preserving Data Generation for Humanoid Whole-Body Loco-Manipulation and Scene Interaction**<br>Lujie Yang, Xiaoyu Huang, Zhen Wu, Angjoo Kanazawa, Pieter Abbeel, Carmelo Sferrazza, C. Karen Liu, Rocky Duan, Guanya Shi<br>[arXiv:2509.26633](https://arxiv.org/abs/2509.26633) | 用交互网格（Interaction Mesh）拉普拉斯形变最小化显式保持“人-地形-物体”空间接触拓扑，消除传统重定向的滑步与穿模，产出 8+ 小时高质量数据，仅用 5 项共享奖励与简单 DR 即在 Unitree G1 跑通 30s 跑酷与全身搬运。 | **失效条件**：拉普拉斯几何保形仍属运动学接触保持，未显式建模未知重物惯量偏移与关节力矩饱和下的动态滑移。<br>**算法洞见**：接触几何保真度远胜于堆叠复杂奖励塑形（反面印证 `auto-research` 稀疏/极简奖励原则）。 |
| **BATCH-B-03** | **ICRA 2026**<br>*(Accepted)* | **Adaptive Diffusion Constrained Sampling for Bimanual Robot Manipulation (ADCS)**<br>Haolei Tong, Yuezhe Zhang, Sophie Lueth, Georgia Chalvatzaki (TU Darmstadt)<br>[arXiv:2505.13667](https://arxiv.org/abs/2505.13667) | 在能量扩散模型中统一李代数相对/绝对位姿等式约束与 SDF 不等式约束，用 Transformer 推理期动态加权约束能量并结合两阶段 Langevin 重采样，显著提升双臂精密协同多样性与泛化。 | **失效条件**：重度依赖精确物体 SDF 几何模型，且两阶段 Langevin 采样推理开销高，难以直接支撑高频强接触闭环修正。<br>**算法洞见**：双臂任务本质存在强相对等式流形，直接独立采样左右臂必然破坏闭链几何（直接启发 `CHAIN-B1`）。 |
| **BATCH-B-04** | **ICRA 2026**<br>*(Accepted)* | **Safe and Optimal Variable Impedance Control via Certified Reinforcement Learning (C-GMS)**<br>Shreyas Kumar, Ravi Prakash (IISc)<br>[arXiv:2511.16330](https://arxiv.org/abs/2511.16330) | 提出认证高斯流形采样（C-GMS），将 DMP + 变阻抗（VIC）的 RL 探索严格限制在数学可证明的李雅普诺夫稳定与执行器可行增益流形上，免惩罚项保证每次 rollout 稳定且在有界模型误差下跟踪误差有界。 | **失效条件**：基于固定 DMP 轨迹原语，难以直接泛化到多物体视觉闭环 VLA / 扩散策略的高维观测条件场景。<br>**算法洞见**：把变阻抗刚度参数化在稳定流形内可彻底消除在线 RL 探索期发散炸机，与冻结视觉底座结合极具威力（直接启发 `CHAIN-B1`）。 |
| **BATCH-B-05** | **ICRA 2026**<br>*(Accepted)* | **Symmetry-Aware Fusion of Vision and Tactile Sensing via Bilateral Force Priors for Robotic Manipulation**<br>Wonju Lee, Matteo Grimaldi, Tao Yu<br>[arXiv:2602.13689](https://arxiv.org/abs/2602.13689) | 针对朴素视触融合在插装中反常退化的问题，提出跨模态 Transformer（CMT）并施加源自牛顿第三定律的双边力对称物理正则，在 TacSL 插装基准达 96.59%，逼近特权真值力配置（96.09%）。 | **失效条件**：强依赖双指高分辨率视觉触觉皮肤，单侧接触或换用非对称异质指垫时双边力对称假设部分失效。<br>**算法洞见**：多模态接触融合不能靠暴力拼接特征，必须嵌入力学守恒/对称结构先验才能逼近特权感知性能。 |
| **BATCH-B-06** | **ICRA 2026**<br>*(Accepted)* | **Closed-Loop Action Chunks with Dynamic Corrections for Training-Free Diffusion Policy (DCDP)**<br>Pengyuan Wu, Pingrui Zhang, Zhigang Wang, Dong Wang, Bin Zhao, Xuelong Li<br>[arXiv:2603.01953](https://arxiv.org/abs/2603.01953) | 针对扩散动作块在动态场景中响应滞后，集成自监督动态特征编码器、交叉注意力融合与非对称动作编解码器，在不重训扩散主干下以 +5% 算力实现实时闭环动作块纠偏（动态 PushT 适应性 +19%）。 | **失效条件**：仅验证于二维平面动态推挤与简单任务，未处理 3D 非光滑刚体接触突变与底层电机执行滞后耦合导致的相位发散。<br>**算法洞见**：证明“冻结慢速生成动作块 + 轻量实时闭环动态纠偏层”是攻克延迟的可行范式（需在 `CHAIN-B2` 中升级至 3D 接触感知预估并正面对比）。 |

*(注：ICRA 2026 同会亦核验收录高相关硬件/系统对照参考：`2602.16127` **Reactive Slip Control** [PzE+PzR 混合触觉 + 4ms 内力优化实现亚 50ms 滑移反射]、`2603.27452` **Anisotropic Friction Modulation using Passive Rollers** [Best Manipulation Finalist，机械指尖被动滚轮切换各向异性摩擦]、`2602.02269` **multipanda_ros2** [双臂实时 ROS2 闭环 Sim2Real 框架]。)*

### 2.2 IROS 2026（匹兹堡，5 篇）

| 编号 | 会议与荣誉 | 论文标题、作者与核验链接 | 核心机制与实测结论 | 物理失效条件与算法洞见 |
|---|---|---|---|---|
| **BATCH-B-07** | **IROS 2026**<br>*(Best Mobile Manipulation Paper)* | **SteadyTray: Learning Object Balancing Tasks in Humanoid Tray Transport via Residual Reinforcement Learning**<br>Anlun Huang, Zhenyu Wu, Soofiyan Atar, Yuheng Zhi, Michael Yip (UCSD)<br>[arXiv:2603.10306](https://arxiv.org/abs/2603.10306) | 提出分层残差 RL 架构 ReST-RL，显式解耦底层双足步态策略与末端托盘动态稳定残差模块，并在仿真中注入控制延迟以抵消步态振荡与外力冲击，Unitree G1 零样本 Sim2Real（变速追踪 96.9%、外力抗扰 74.5%）。 | **失效条件**：仅覆盖非固连物体平面托举稳态，未涉及双手夹持/紧公差接触装配中的闭链内力冲突。<br>**算法洞见**：再次在顶会最高奖层面证实“冻结稳定底座 + 低维物理目标残差 RL”在真机 Sim2Real 上全面压倒端到端单块黑盒训练。 |
| **BATCH-B-08** | **IROS 2026**<br>*(Best Student Paper Award)* | **Flatness-Preserving Residual Learning for Real-Time Tight Quadrotor Formation Flight**<br>Pei-An Hsieh, Fengjun Yang, Nikolai Matni, M. Ani Hsieh (UPenn)<br>[arXiv:2607.12275](https://arxiv.org/abs/2607.12275) | 学习捕获气动下洗耦合的物理结构保持残差动力学，严格保持多机系统微分平坦性以支持线性反馈线性化前馈抵消；仅需 **< 30 秒真实飞行数据**与 **5ms 控制闭环**即降误差 31%，以低 1 个量级算力追平 SOTA NMPC。 | **失效条件**：依赖光滑可微平坦映射，机器人刚体接触的互补非光滑跳变会破坏全局微分平坦性。<br>**算法洞见**：极具启发的跨领域方法论——**残差学习必须保持底层控制系统的代数/流形结构（如正定阻抗/可逆动作映射）**，从而实现极少真实数据（秒级/数条轨迹）快速标定与毫秒级闭环。 |
| **BATCH-B-09** | **IROS 2026**<br>*(Accepted)* | **EquiBim: Learning Symmetry-Equivariant Policy for Bimanual Manipulation**<br>Zhiyuan Zhang, Aditya Mohan, Seungho Han, Wan Shou, Dongyi Wang, Yu She (Purdue)<br>[arXiv:2603.08541](https://arxiv.org/abs/2603.08541) | 将双臂本体与任务的左右物理镜像对称建模为观测与动作空间上的群作用，施加模型无关的等变约束，兼容图像/点云与末端/关节空间，在公开双臂基准 **RoboTwin** 与真机上显著提升分布偏移鲁棒性。 | **失效条件**：仅约束几何镜像对称（离散 $\mathbb{Z}_2$ 群），在非对称双臂角色分工（如左扶右插）或双臂接触内力失衡时无法提供力学柔顺保护。<br>**算法洞见**：为双臂操作提供了极佳的公开 3D 强基准锚点（`RoboTwin`）与互补的几何归纳偏置。 |
| **BATCH-B-10** | **IROS 2026**<br>*(Accepted)* | **From Reach to Insert: Tactile-Augmented Precision Assembly under Sub-Millimeter Tolerances**<br>Xinpan Meng, Siyao Huang, JingPu Yang, Muyuan Ma, Zhenghua Ma, Lijun Han, Gao Yuan, Houcheng Li, Long Cheng (CASIA)<br>[arXiv:2605.04649](https://arxiv.org/abs/2605.04649) | 两阶段精密插装框架：Stage 1 用 IL 学泛化抓取接近，Stage 2 用触觉组采样（加密关键接触段）+ 触觉 Critic RL 学柔顺插装与自救；在 0.05mm 极紧间隙达 67% 成功率，同时将最大接触力降 60%、力矩降 44%。 | **失效条件**：严重依赖高带宽指尖触觉传感器信号构造触觉组采样与 Critic；两阶段硬切换在接近边界误差稍大时易丢接触。<br>**算法洞见**：证实**接触段样本富集 + 显式抑力指标（Peak Force / Safe-SR）**是精密装配真正区别于“100N 硬怼成功”的核心评价标准。 |
| **BATCH-B-11** | **IROS 2026**<br>*(Accepted)* | **Temporal Policy: History-Initialized Action Generation for Robotic Learning from Demonstration**<br>Dylan Miller, Martin Jagersand (UAlberta)<br>[arXiv:2607.29482](https://arxiv.org/abs/2607.29482) | 摒弃无信息标准高斯噪声先验，基于随机插值（Stochastic Interpolants）用机器人近期历史动作状态初始化生成流，显式耦合历史与未来动作块，将传输代价降近 1 个量级并实现 19.1ms 推理延迟（双 7-DoF Barrett WAM 真机验证）。 | **失效条件**：历史强耦合先验在突发接触碰撞或环境骤变时容易引入“历史惯性捷径”（呼应本仓 `FALS-05` `prev_vel` 因果惯性陷阱），需显式检测接触跳变打断惯性。<br>**算法洞见**：直接打通生成流几何与实时高频闭环延迟瓶颈，也是 `CHAIN-B2` 必须正视的近邻机制。 |

*(注：IROS 2026 同会亦核验收录关键系统对照：`2608.19059` **LT-Mem** [IROS 2026 Best Paper，波动感知三层时空记忆]、`2603.14068` **Stiffness Copilot** [腕部视觉预测方向性刚度矩阵用于遥操作共享控制]、`2603.08560` **CONTACT** [视触拆卸力场 vs RGB 对比]、`2609.26313` **SafeLoop** [非侵入式 VLA 风险预测与关节空间安全回退，降危 70%]、`2610.17298` **LfDI** [延迟人类干预下的代价反推模仿学习]、`2609.21818` **LunaDrive** [96V/80A GaN FET 延迟补偿电机驱动器]。)*

### 2.3 Humanoids 2026（圣克拉拉，2026.12 刚闭幕，5 篇）

| 编号 | 会议与荣誉 | 论文标题、作者与核验链接 | 核心机制与实测结论 | 物理失效条件与算法洞见 |
|---|---|---|---|---|
| **BATCH-B-12** | **Humanoids 2026**<br>*(Accepted)* | **Safety-Gated Sim-to-Real: Pre-Deployment Verification of Policies (SG-SR)**<br>Mohamad H. Danesh, Maxime Wabartha, Stanley Wu, Joelle Pineau, Hsiu-Chin Lin (McGill / Mila)<br>[arXiv:2507.06111](https://arxiv.org/abs/2507.06111) | 在域随机化之上构建部署前安全门控：训练期施加排斥目标放大 Critic 集成在未掌握动力学上的分歧，部署前仅用 **10 条目标机器低速无奖遥操作**做校准统计检验，不上机即精准捕获负载/摩擦边界错配（ANYmal-D 实测跨三地面零样本成功）。 | **失效条件**：① 强绑定 RL Critic 集成，无法直接用于无 Critic 的扩散/流模仿策略与 VLA；② 拦截后仅能返回仿真手工调大 DR 重训，缺乏基于该 10 条无奖轨迹的直接在线适配能力。<br>**算法洞见**：提出了一个极硬核的顶会问题范式——“上机前免高危试跑的动力学失配校验”（直接启发 `CHAIN-B3`）。 |
| **BATCH-B-13** | **Humanoids 2026**<br>*(Accepted)* | **Adaptive Whole-Body MPC with Optimal Posture Planning for Humanoid Robots under Unknown Payloads**<br>Manh Cuong Nguyen, Duc Cuong Vu, Viet Anh Vu, Duc Tuan Pham, Toan Nguyen, Minh Hiep Phung, Ngo Anh Vien, Minh Nhat Vu<br>[arXiv:2610.12972](https://arxiv.org/abs/2610.12972) | 融合质心 MPC、面向未知负载模型失配的自适应支腿补偿力矩控制，以及基于三阶积分模型的 CoM 稳定最优姿态规划器，显著降低未知变负载搬运与蹲起切换时的跟踪退化与失稳风险。 | **失效条件**：模糊自适应补偿器规则手工设计、对高频非光滑碰撞与双臂相对扭转内力建模不足。<br>**算法洞见**：揭示未知负载不仅改变重力前馈，还会通过闭链运动学改变整机等效刚度与平衡裕度。 |
| **BATCH-B-14** | **Humanoids 2026**<br>*(Accepted)* | **Learning a Whole-Body Pivot-Walking Gait for Heavy-Box Transport with a Humanoid**<br>Rikuto Hidaka, Tsung-Yuan Chen, Kento Kawaharazuka (UTokyo)<br>[arXiv:2611.33828](https://arxiv.org/abs/2611.33828) | 单一端到端 RL 策略联合协调迈步、平衡与双臂重箱交替枢轴翻转搬运；真机部署时因缺实时物体位姿将进度相位改为周期时钟，5/5 次搬运超 1m，但**每次试验均以触发底盘倾角安全急停告终**。 | **失效条件**：真机无物体状态反馈下，用开环周期时钟取代真实接触进度导致累积相位滑移，最终必然撞上稳定安全边界。<br>**算法洞见**：一针见血的真机教训——多接触任务绝不能靠开环时间表硬推，必须利用本体跟踪残差/接触力反馈闭环调制相位与阻抗。 |
| **BATCH-B-15** | **Humanoids 2026**<br>*(Accepted)* | **OmniVIC: A Self-Improving Variable Impedance Controller with Vision-Language In-Context Learning for Safe Robotic Manipulation**<br>Heng Zhang, Wei-Hsing Huang, Gokhan Solak, Arash Ajoudani (IIT)<br>[arXiv:2510.17150](https://arxiv.org/abs/2510.17150) | 用 RAG 记忆库 + VLM 上下文推理依据图像和任务语义输出任务级变阻抗参数，并辅以实时 F/T 力矩限幅保护，在跨场景接触操作中将基线平均成功率从 27% 提升至 61.4% 并减少过力违规。 | **失效条件**：VLM 推理秒级延迟无法实现毫秒级高频阻抗切换，且仍需昂贵 F/T 传感器兜底；记忆检索受限于历史库覆盖。<br>**算法洞见**：语义高层定柔顺方向 + 毫秒低层闭环定瞬时刚度，二者必须在时间尺度上彻底解耦。 |
| **BATCH-B-16** | **Humanoids 2026**<br>*(Accepted)* | **Bridging Task Planning and Execution for Language-Conditioned Bimanual Manipulation**<br>Emanuele Cuzzocrea, Giuseppina Iannotti, Luca Rossini, Arturo Laurenzi, Nikos Tsagarakis (IIT)<br>[arXiv:2611.12409](https://arxiv.org/abs/2611.12409) | 面向杂乱环境双臂人形（CENTAURO）的执行感知零样本 VLM 规划框架：将语义关系与运动学可执行约束编码进结构化场景表征，组织带前后置条件的并行双臂阶段，并靠分层校验器按执行历史做局部恢复，大幅减少无谓全量重规划。 | **失效条件**：并行双臂调度停留在高层离散子技能前后置条件，无法处理连续协同接触期间两臂底层微米级力/位耦合失调。<br>**算法洞见**：与 `Symskill` 形成上下呼应——高层执行感知调度解决了“做哪一步”，但连续闭链接触阶段仍需低层物理协同策略护航。 |

*(注：Humanoids 2026 同会亦核验收录高相关硬件/控制参考：`2611.24279` **QDD-MM** [准直驱低减速比高反向驱动肌腱模块，消除专用力传感需求]、`2610.36546` **REACH** [Unitree G1 历史条件潜表征多接触爬行分层 RL]、`2610.36452` **Stochastic Motion Tokenization** [随机运动令牌全身控制]。)*

---

## 三、已过“Q1–Q4 去壳查重 + `P-Accept` 0-Token 真录用库扫描”的 3 条高成活率候选课题

> **算力与方法论原则（告别 10 行推理小补丁陷阱）**：以下 3 条课题全部配备 **`L40S 48GB` FP32 真实学习方案**（Tier-1 `45 min` 证伪实验 + Tier-2 `2–8 h` 完整训练），严格控制可训练自由度 `< 1M` 参数（坚决规避 `FALS-31` 全参 $10^8+$ 在线 RL 坍缩与 `FALS-36` 去噪丢正则陷阱），全部采用公开 3D 强基准（禁用 `RoboDojo`），强制同场对决经典控制钢人基线与近邻学习方法，目标诚实净增益 **`+5 ~ +15 pp`**，绝不自评孤立准入分。

---

### 候选课题 B1（首推双臂接触线）：`COOP-REL-COMPLIANCE` —— 双臂绝对-相对协同流形解耦与无外力传感器认证柔顺残差学习

- **拟定英文标题**：*Decoupled Absolute-Relative Compliance Residual Learning for Contact-Rich Bimanual Manipulation*
- **推荐目标顶会**：**主攻 `RSS 2027`**（8 页正文，强调原创物理流形解耦与认证变阻抗学习机制） / **次选 `IROS 2027`**（6–8 页 IEEE 双栏 + 2 分钟双臂闭链挤压/装配对比实拍/仿真视频）
- **核心痛点溯源**：综合 `ADCS (ICRA'26)`、`C-GMS (ICRA'26)`、`EquiBim (IROS'26)`、`SteadyTray (IROS'26)`、`Pivot-Walking (Humanoids'26)`。现有视觉动作块双臂策略独立输出左右臂位姿增量 $(a_L, a_R)$，在闭链协同搬运、插装与交接中面临经典“刚度悖论”：**全局高刚度**诱发毫米级定位误差放大为数十牛顿的破坏性内力对抗（卡死/弹飞），而**全局低刚度**则丧失对重物与重力/外力的绝对追踪精度。

#### 1. 去壳查重（Q1–Q4）与 `P-Accept` 0-Token 真录用库扫描结论
- **Q1–Q4 去壳查重结果（`YELLOW-GREEN`，需正面引用并锁定边界）**：
  - 经典多臂控制：`Caccavale & Uchiyama`、`Loew (2025)` 与 `Adorno (2025–2026)` 建立了双臂 Cooperative Task Space (CTS) 绝对-相对运动学分解与静态阻抗分配，但**均为无视觉、无学习的固定刚度/手工规则控制器**；
  - 单臂 SPD 变阻抗与力学习：`C-GMS (ICRA'26, 2511.16330)`、`FORTE` 与 `CoTaP` 在 SPD 流形上学习单臂变阻抗，未解决双臂绝对-相对内力耦合且多数需 F/T 传感或单 DMP 原语；
  - 双臂变阻抗 RL：`Da-Vil (ICRA 2025, 2410.19712)` 在双臂 RL 中学习变阻抗，但为从零状态 RL 且依赖外部力矩传感，未挂载冻结/预训练视觉动作块策略，亦未将无传感器本体残差差分映射到绝对刚性/相对认证柔顺子空间。
- **本地 0-Token `P-Accept search-peers` 实测读数（全三会 Top-1 相似度 `< 0.26`，0 直接撞车）**：
  - `RSS 2026`（210 篇真录用）：Top-1 `One-Shot Bimanual Demo Synthesis` (`0.2230`)、Top-2 `Force Policy` (`0.2020`, `rss22/p128`, 单臂交互框需 F/T 传感)、Top-9 `Minimalist Compliance Control` (`0.1171`)；
  - `IROS 2025`（400 篇真录用）：Top-1 `ManiDP` (`0.2543`, 运动学可操作度扩散，非接触内力柔顺)、Top-7 `DOB-CBF Residual RL` (`0.1084`)；
  - `ICRA 2025`（398 篇真录用）：Top-1 `ForceMimic` (`0.2404`, 需外接力传感)、Top-2 `Adaptive Compliance Policy` (`0.2286`, `2410.09309`, 单臂近似柔顺)、Top-7 `Da-Vil` (`0.1193`, `2410.19712`)。
- **可证伪 `delta_boundary`**：完全放弃“首创双臂绝对-相对坐标”或“首创 SPD 阻抗”宣称；明确增量边界为：**在零外接 F/T 传感器的冻结视觉双臂策略之上，仅由双臂本体跟踪残差差分驱动，学习严格保持“绝对高刚度 × 相对 SPD 李雅普诺夫认证动态柔顺”的低维结构化残差策略（`< 250K` 参数），击败所有静态 CTS 阻抗与非结构化 `ResiP` 残差 RL。**

#### 2. 真实学习机制（L40S 48GB FP32 · 低维结构化认证残差）
1. **绝对-相对协同流形变换**：将预训练视觉双臂策略生成的标称位姿块 $(\hat{x}_L, \hat{x}_R)$ 实时映射为绝对质心位姿 $x_{\text{abs}} = \tfrac{1}{2}(x_L + x_R)$ 与相对抓取构型 $x_{\text{rel}} = x_R - x_L$（姿态取 $\mathrm{SE}(3)$ 对数映射相对旋转）。
2. **零特权本体内力代理观测**：构造双臂绝对跟踪残差 $e_{\text{abs},t} = \tfrac{1}{2}(e_{L,t} + e_{R,t})$ 与**相对挤压对抗残差** $e_{\text{rel},t} = e_{R,t} - e_{L,t}$（$e_{*,t} = x_{*,\text{cmd},t-1} - x_{*,\text{prop},t}$），无需任何外接 F/T 传感器即可毫秒级捕捉双臂闭链内力冲突。
3. **SPD 认证双通道残差头（`< 250K` 参数，严守 `FALS-31`）**：以视觉特征摘要 + $(x_{\text{rel}}, e_{\text{abs}}, e_{\text{rel}})$ 为输入，轻量 MLP 输出：① 相对子空间微小同步修正 $\Delta x_{\text{rel}}$；② 经 Cholesky 指数映射投影到正定对称流形 $\mathcal{S}^+_{++}$ 与阻尼比约束区 $[K_{\min}, K_{\max}]$ 内的**状态条件化相对刚度矩阵 $K_{\text{rel}}(s) \succ 0$**（绝对刚度 $K_{\text{abs}}$ 保持高刚度锚定防下坠），由底层阻抗/等效位置-刚度接口执行。训练采用 **Off-Policy SAC / 稀疏 0/1 成功 + 物理过力硬截断约束（不加非法手工稠密 shaping）**，在 L40S 上单任务 2–4 小时完成 3-seed 收敛。

#### 3. 严苛平凡基线矩阵（必同场硬刚）
1. `Frozen-Base-Bimanual`：原版预训练双臂视觉策略（DP / ACT / $\pi_{0.5}$）；
2. `Classic-LowPD-Global`：经典控制全局降刚度 PD（验证“全局变软导致绝对轨迹下坠/脱手”悖论）；
3. `Classic-Static-CTS-Impedance`：**最强经典控制钢人基线**——固定“绝对高刚度 + 相对低刚度”的静态 CTS 阻抗控制（手工扫 3 档静态相对刚度取最优！验证需要“夹紧期硬 + 对准插入期软”的状态动态切换）；
4. `Veto1-LiveEMA-h3`：3 行 `Live-EMA` 平滑 + 高频重规划 `h=3`（呼应 `FALS-25`）；
5. `Unstructured-ResiP`：同等参数量、无绝对-相对分解与无 SPD 认证的全空间残差 RL（`FALS-14` 最强学习守门员）。

#### 4. `L40S 48GB` 45 分钟 Tier-1 证伪方案（禁用 `RoboDojo`）
- **公开 3D 强基准**：`RoboTwin` 2.0 双臂高接触硬子集（`dual_bottles_pick_hard`、`blocks_stack_hard`、`handover_block`，基础 SR 处于 `30%–65%` 黄金分辨区）+ `RoboMimic Transport`（严禁 `RoboDojo`，严格 `torch.float32`）。
- **Step 0（10 min 现象验尸）**：在 `Frozen-Base-Bimanual` 上跑 64 局独立初始态，统计失败局中因“双臂闭链挤压过力/相对位姿漂移脱手”导致的失败占比；**若该物理故障占比 `< 25%` 或静态 `Classic-Static-CTS` 已拉平天花板，10 分钟当场止损**。
- **Step 1（35 min 轻量 Tier-1 实训与 CRN 盲测）**：在 2 个代表任务上用 L40S FP32 训练 `< 250K` 认证相对柔顺残差头与 `Unstructured-ResiP`（严格同交互预算），在 `n=64` 独立 CRN 局同时评估 `Task-SR` 与 `Safe-SR`（满足峰值接触力阈值）。
- **硬止损门**：若 `COOP-REL-COMPLIANCE` 未能相对 `max(Frozen-Base, Classic-Static-CTS, LiveEMA+h3, Unstructured-ResiP)` 取得 **`>= +5.0 pp`** 净增益（exact McNemar $p < 0.05$）或峰值内力反升，立即止损，不进入 Tier-2 扩表。

---

### 候选课题 B2（系统闭环与延迟-执行器耦合线）：`CONTACT-SMITH-DELAY` —— 接触突变感知潜空间史密斯预估与在线延迟-执行器滞后辨识残差控制

- **拟定英文标题**：*Contact-Aware Latent Smith Predictor and Online Delay-Actuator Adaptation for Asynchronous Visuomotor Control*
- **推荐目标顶会**：**主攻 `IROS 2027`**（IEEE 双栏 6–8 页 + 1–3 分钟“多档变延迟 + 执行器滞后冲击”高清仿真/系统并排视频，高度契合 IROS 工程闭环与实时控制审美） / **次选 `RSS 2027`**（强调非光滑接触下史密斯预估发散定理与系统辨识闭环）
- **核心痛点溯源**：综合 `DCDP (ICRA'26)`、`Temporal Policy (IROS'26)`、`SteadyTray (IROS'26)`、`LunaDrive (IROS'26)`、`LfDI (IROS'26)` 与台账 `VLALagBench (2611.03103)`。真实异步控制栈存在**可变推理延迟 $\tau_{\text{inf}} \in [40, 160]\text{ ms}$** 与**未建模执行器滞后/齿隙/摩擦**的串联耦合。经典运动学 EKF / Smith Predictor 在自由空间有效，但在**刚体接触建立瞬间（速度不连续跳变）会继续按惯性向前外推穿墙状态**，诱发剧烈反弹振荡；而盲目扩大 Delay Randomization（`2610.32277`）又付出严重的全局慢速保守代价。

#### 1. 去壳查重（Q1–Q4）与 `P-Accept` 0-Token 真录用库扫描结论
- **Q1–Q4 去壳查重结果（`YELLOW-GREEN`，精准避开已知撞车区）**：
  - 已知撞车区规避：完全避开 `2610.14997 / 2612.10747`（零 VJP 异步动作块后缀拼接）与 `VLA-02 (FALS-33)` 的推理期动作块拼缝补丁；
  - 核心近邻对比：`A2C2`（OpenReview 异步动作块实时校正头）采用纯黑盒时间步修正网络，未建模**接触非光滑前向状态预估**与**未知执行器滞后在线辨识**；`DCDP (ICRA'26, 2603.01953)` 聚焦动态目标视觉特征融合而非延迟-执行器耦合相移；`2610.32277`（Delay Randomization）为无辨识盲域随机化；`CoCo-InEKF (RSS'26, p178)` 做足式接触协方差状态估计而非操作异步动作延迟补偿。
- **本地 0-Token `P-Accept search-peers` 实测读数（全三会 Top-1 相似度 `< 0.20`，极低碰撞风险）**：
  - `RSS 2026`：Top-1 `DR-SVI` (`0.1966`)、Top-4 `CoCo-InEKF` (`0.1476`, `rss22/p178`)、Top-10 `Latent Policy Steering` (`0.1137`)；
  - `IROS 2025`：Top-1 `Online SysID KF for Quadrupeds` (`0.1405`, `2506.13432`)、Top-7 `Impact of Temporal Delay on Radar-Inertial Odometry` (`0.0899`)；
  - `ICRA 2025`：Top-1 `ForceMimic` (`0.1497`)、Top-3 `Physically-Consistent Parameter ID in Contact` (`0.1397`, `2409.09850`)、Top-5 `Cycloidal QDD Actuator` (`0.1215`)。
- **可证伪 `delta_boundary`**：放弃“首创异步纠偏头”宣称；明确科学边界为：**揭示并量化经典线性 EKF / Smith Predictor 在非光滑接触跳变处的“穿墙外推发散”误差，提出融合“历史命令-本体残差在线隐辨识 $(\hat{\tau}, \hat{\phi}_{\text{act}})$ + 接触感知潜空间前向状态预估 $\hat{s}_{t+\hat{\tau}}$ + 低维残差动作修正”的端到端轻量架构（`< 600K` 参数），在变延迟+执行器滞后耦合区同时击败 `EKF Smith Predictor`、`Blind Delay Randomization`、`Live-EMA + h=3` 与 `A2C2` 风格无预估校正头。**

#### 2. 真实学习机制（L40S 48GB FP32 · 接触感知史密斯预估 + 在线隐辨识）
1. **在线延迟-执行器滞后隐编码器（`< 150K` 参数）**：输入过去 $W=8$ 个控制步的零特权闭环历史 $\{(u_{t-k}, q_{t-k}, \dot{q}_{t-k})\}_{k=1}^W$，用 1D-TCN 在线回归等效纯滞后与一阶电机时间常数潜向量 $z_{\text{lag},t}$（自监督动力学一步重构损失 + 仿真多延迟-执行器配置域训练，零特权真机可零样本运行）。
2. **接触感知潜空间史密斯预估器（`< 300K` 参数）**：不同于线性运动学外推，预估器以当前状态、待执行在途动作队列 $u_{t-\hat{\tau}:t}$、局部腕部视觉嵌入及瞬时跟踪残差跳变 $\|e_t\|_2$ 为输入，预测未来真实可到达的**接触一致状态** $\hat{s}_{t+\hat{\tau}}$（撞击刚体表面时预测速度饱和归零而非穿墙，直接消除 Smith 穿墙过冲）。
3. **条件化低维残差动作头（`< 150K` 参数）**：基于 $(\hat{s}_{t+\hat{\tau}}, z_{\text{lag},t})$ 对冻结基座动作块施加毫秒级相位超前与接触阻尼修正（在 `L40S 48GB` 上以仿真多档延迟/执行器滞后轨迹做监督动力学预热 20m + 稀疏成功门控残差微调 2–4h）。

#### 3. 严苛平凡基线矩阵（必同场硬刚）
1. `Vanilla-Async`：原版冻结策略直接暴露于变延迟 + 执行器滞后；
2. `Veto1-LiveEMA-h3`：3 行 `Live-EMA` 平滑 + 缩短重规划步长 `h=3`（`FALS-25` 必配钢人）；
3. `Classic-Kinematic-EKF-Smith`：**最强经典控制钢人基线**——标准常速度/线性化运动学 EKF 史密斯预估器（前向推进 $\tau$ 步状态再查策略，直接检验“接触瞬间穿墙外推”是否真比我们差！）；
4. `Blind-Delay-DR`：同等算力下不带在线隐辨识的宽区间盲延迟域随机化策略（`2610.32277` 同款机理，检验“低延迟区水床保守退化”）；
5. `A2C2-Style-Blackbox-Head`：同参数量、仅以标量时间步与当前状态输入的黑盒动作块校正头（无在途队列史密斯预估与无执行器隐辨识）。

#### 4. `L40S 48GB` 45 分钟 Tier-1 证伪方案（禁用 `RoboDojo`）
- **公开 3D 强基准**：`ManiSkill3`（`PegInsertionSide-v1`、`PlugCharger-v1`、`PickCube-Dynamic`）+ `MetaWorld-MT50` 强接触/动态子集（`peg-insert-side`, `door-lock`, `button-press-topdown`），注入物理严谨的异步控制栈：**变延迟 $\tau \sim \text{LogNormal}(80\text{ms}) \cap [40, 160]\text{ms}$ + 一阶执行器滞后（$\tau_m \in [15, 50]\text{ms}$）与库仑静摩擦偏移**（严格 `torch.float32`，禁用 `RoboDojo`）。
- **Step 0（15 min 现象与经典 EKF 穿墙诊断）**：在 `Vanilla-Async` 与 `Classic-Kinematic-EKF-Smith` 上各跑 `n=64` 独立局，量化：**① 延迟+滞后导致的 SR 退化是否 `>= 15 pp`（保证非准静态免疫情形）；② 自由空间 vs 接触区 EKF 预估误差是否出现 `>= 3×` 跳升（穿墙证据）**。若两者任一不成立，15 分钟直接止损。
- **Step 1（30 min 轻量 Tier-1 训练与盲测）**：在 L40S FP32 训通接触感知史密斯预估器 + 轻量残差头（`n=64` 独立 CRN，跨低延迟 40ms 护栏区 + 高变延迟 120ms 失配区双测；若失败局超时 `> 70%` 必补测 `2× max_steps`）。
- **硬止损门**：高变延迟+执行器滞后区相对 `max(Classic-EKF-Smith, Blind-Delay-DR, LiveEMA+h3, A2C2-Blackbox)` 净提升 **`< +5.0 pp`**（$p \ge 0.05$），或在低延迟标称区掉点 **`> 1.5 pp`**，立即止损。

---

### 候选课题 B3（跨顶会普适机理线 · 兼冲 `RSS 2027` & `ICML 2027`）：`PRE-DEPLOY-INV-GATE` —— 无 Critic 预训练流策略的部署前共形动力学失配门控与可逆低秩执行器适配

- **拟定英文标题**：*Pre-Deployment Dynamics Mismatch Gating and Invertible Low-Rank Actuator Adaptation for Pretrained Visuomotor Policies*
- **推荐目标顶会**：**主攻 `RSS 2027`**（Sim2Real 部署前验证 + 零奖励快速适配闭环，直击真机核心痛点） / **强兼顾 `ICML 2027`**（跨架构普适的“流策略逆动力学共形检测 + 动作空间可逆流形适配”统计与生成学习理论） / **备选 `IROS 2027`**
- **核心痛点溯源**：综合 `Safety-Gated Sim-to-Real (Humanoids'26, 2507.06111)`、`Flatness-Preserving Residual (IROS'26 Best Student Paper, 2607.12275)`、`Adaptive Whole-Body MPC (Humanoids'26, 2610.12972)` 与台账 `PEA (2611.28308)`。`SG-SR` 率先提出“上机前靠 10 条低速无奖遥操作校验策略是否可安全部署”，但存在两大硬限制：**① 强依赖 RL Critic 集成，对当前主流无 Critic 的模仿/扩散/流操作策略完全失效；② 发现动力学失配后只能退回仿真盲目扩域重训，白白浪费了这 10 条宝贵的目标动力学交互数据。**

#### 1. 去壳查重（Q1–Q4）与 `P-Accept` 0-Token 真录用库扫描结论
- **Q1–Q4 去壳查重结果（`GREEN-YELLOW`，跨机器人与 ML 双轨均处明显空白）**：
  - 运行时视觉 OOD 监控：`SAFECAST (2026)`、`Hide-and-Seek (NeurIPS'26)`、`SafeContract (2026)` 与本仓 `VLA-03 (FALS-20)` 均需**先冒险上机运行目标策略**再监测运行时视觉/隐状态异常，且不能修复物理动力学偏移；
  - 部署前动力学门控：`SG-SR (Humanoids'26, 2507.06111)` 强依赖 RL Critic 集成且“只拦不修”；`PEA (2611.28308)` 仅测开局自由空间单轴执行器增益，无法捕获负载×摩擦×接触刚度耦合偏移；
  - 适配算子：`Warp RL (2025/2026)` 指出严重动力学/几何失配下简单加法残差失效并引入可逆动作变换，但用于在线有奖 RL；`ICML 2026` 录用的 `Adaptive LoRA` / `Bayesian-LoRA` / `FlexRank` 全为纯 NLP/ViT 权重微调，无一涉及无奖物理逆动力学共形门控与动作空间可逆执行器对齐。
- **本地 0-Token `P-Accept search-peers` 实测读数（机器人三会全 `< 0.20`，ICML 为纯通用 LoRA 零机器人碰撞）**：
  - `RSS 2026`：Top-1 `TouchGuide` (`0.1950`, 推理期触觉引导)、Top-7 `asRoBallet` (`0.0866`, 摩擦感知 RL)；
  - `IROS 2025`：Top-1 `LoL-NMPC` (`0.1120`)、Top-6 `SHIELD` (`0.0810`)；
  - `ICRA 2025`：Top-1 `State Diffusion + IDM` (`0.1213`, `2503.23271`)、Top-8 `Extended Friction Models` (`0.0733`)；
  - `ICML 2026`（6,341 篇真录用）：Top-1 `Adaptive Utilization of LoRA` (`0.3699`)、Top-4 `Bayesian-LoRA` (`0.2619`)、Top-8 `FlexRank` (`0.2304`)——全部为纯语言/视觉模型 LoRA，**0 篇涉及具身无奖部署前动力学门控与可逆动作适配**。
- **可证伪 `delta_boundary`**：正面引用 `SG-SR`、`PEA`、`SAFECAST`、`Warp RL` 与 `Flatness-Preserving Residual`，严守边界：**① 面向无 Critic 的任意黑盒预训练扩散/流操作策略，仅用 5–10 条目标环境低速无奖安全轨迹完成部署前动力学失配共形门控（严格遵守 `G27` 先过 2 分钟零效应合成负对照防循环协议！）；② 一旦门控报警，直接利用同一批无奖轨迹训练一个 `< 150K` 参数的动作空间可逆仿射/耦合流适配器（Invertible Actuator Adapter），在不修改基座视觉流形、零真机奖励试跑、零仿真重训 DR 条件下消除执行器刚度/阻尼/负载/摩擦失配。**

#### 2. 真实学习机制（L40S 48GB FP32 · 逆动力学共形门控 + 零奖可逆动作适配）
1. **无 Critic 部署前动力学失配共形门控（Stage 1）**：
   - 在源仿真标称分布上，基于策略已有的离线轨迹（零额外环境奖励）预训练一个极轻量标称状态转移/逆动力学残差模型 $f_{\text{src}}^{-1}(s_t, s_{t+1}) \to \hat{u}_t$，并在留出标称验证集上标定非共形残差分数 $r_t = \| u_t - f_{\text{src}}^{-1}(s_t, s_{t+1}) \|_2$ 的共形分位数阈值 $\hat{q}_{1-\alpha}$；
   - 部署前仅在目标环境采集 **5–10 条低速无奖安全遥操作/基础轨迹** $\mathcal{D}_{\text{probe}}$，计算经验越界率与局部条件加权失配分值 $S_{\text{gap}}(\mathcal{D}_{\text{probe}})$，无需 Critic、无需冒险跑策略即输出校准后的动力学失配风险门控。
2. **零奖可逆低秩动作动力学适配（Stage 2 · `< 150K` 参数）**：
   - 当 $S_{\text{gap}}$ 触发门控报警时，冻结预训练视觉策略 $\pi_{\text{base}}$，利用同一批 $\mathcal{D}_{\text{probe}}$ 学习一个从“源标称动作空间”到“目标失配执行器动作空间”的**保微分同胚可逆动作映射 $g_\phi(a; s_{\text{prop}}) = A_\phi(s_{\text{prop}}) a + b_\phi(s_{\text{prop}})$**（$A_\phi$ 参数化为近恒等低秩+正定对角缩放矩阵，确保恒可逆、初态严格等于恒等映射 $g_{\phi_0}(a)=a$ 且零发散风险）；
   - **纯自监督逆动力学对齐目标（0 奖励、0 仿真重训）**：最小化 $\| g_\phi(f_{\text{src}}^{-1}(s_t, s_{t+1}); s_{\text{prop},t}) - u_t^{\text{tgt}} \|_2^2 + \lambda \|A_\phi - I\|_F^2$，在 `L40S 48GB` 上仅需 **5–15 分钟**完成标定，推理期以 $u_t = g_\phi(\pi_{\text{base}}(o_t); s_{\text{prop},t})$ 实时补偿摩擦/负载/刚度/缩放失配！

#### 3. 严苛平凡基线矩阵（必同场硬刚）
- **门控阶段对照**：① `G27-Null-Synthetic-Check`（2 分钟零效应合成负对照，确认同分布噪声下零假报警）；② `Raw-State-Drift-L2`（纯本体位姿误差阈值）；③ `PEA-SingleAxis-Probe`（仅开局单轴自由空间增益标定，`2611.28308` 基线）；④ `SG-SR-Proxy`（在有 Critic 子集上与 `Humanoids'26 SG-SR` 对比）；
- **适配阶段对照**：① `Frozen-Base-Unadapted`；② `Classic-Global-Gain-Offset`（经典控制 6 行最小二乘全局常数增益+重力偏置标定——**最强经典控制钢人！**）；③ `Additive-Residual-MLP`（非可逆普通加法残差，检验 `Warp RL` 严重失配下加法失效假说）；④ `Target-BC-LoRA`（拿同样 10 条低速无奖非最优轨迹直接做 LoRA 模仿微调——检验低速非任务轨迹直接 BC 是否反而毒化基座策略！）。

#### 4. `L40S 48GB` 45 分钟 Tier-1 证伪方案（禁用 `RoboDojo`）
- **公开 3D 强基准**：`ManiSkill3`（`PegInsertionSide-v1`, `PushCube-v1`, `StackCube-v1`）+ `MetaWorld-MT50` + `RoboMimic Square`，构建 `N=16` 组**真实物理动力学偏移测试网格**（负载质量 0.5×–2.5×、桌面/手指摩擦 0.3×–2.0×、关节 PD 刚度/阻尼 0.4×–1.8×、电机力矩缩放与静摩擦死区，严格 `torch.float32`，禁用 `RoboDojo`）。
- **Step 0（10 min `G27` 零效应负对照 + 门控相关性检验）**：先跑 2 分钟合成零偏移负对照确认 FWER $\le \alpha$；随后在 16 组真实偏移点上检验部署前门控分数 $S_{\text{gap}}$ 与策略实际闭环掉点 $\Delta \text{SR}$ 的 Spearman 秩相关（剔除 `SR=0%` 崩溃点后仍须满足 $\rho \ge 0.70$ 且显著击败 `PEA-SingleAxis` 与 `Raw-State-Drift`）。
- **Step 1（35 min 10 条无奖轨迹适配 + CRN 闭环盲测）**：对门控报警的失配配置，仅用 10 条低速无奖随机/遥操作安全轨迹在 L40S FP32 上 10 分钟内拟合 `Invertible-Actuator-Adapter`，在 `n=64` 独立局上对比全部 4 项适配基线。
- **硬止损门**：门控相关性 `< 0.65` 或在失配轴上相对 `max(Frozen-Base, Classic-Global-Gain-Offset, Additive-Residual-MLP)` 闭环 SR 净提升 **`< +5.0 pp`**（$p \ge 0.05$），或在零偏移标称环境出现 **`> 1.0 pp`** 掉点，立即止损！

---

## 四、三路候选课题战略定位与立项推进优先级建议

| 优先级 | 课题代号 | 主攻 / 兼顾顶会 | 核心物理与学习壁垒 | Tier-1 算力预算 | 最大潜在证伪风险（先攻克） |
|---|---|---|---|---|---|
| **P1（最高综合 ROI）** | **`CHAIN-B3` (`PRE-DEPLOY-INV-GATE`)** | **`RSS 2027`** / **`ICML 2027`** | 跨骨干普适、无 Critic 适用、把 `Humanoids'26 SG-SR` 从“只拦不修”推进到“共形门控+零奖可逆快修”；三会真录用库相似度全部 `< 0.20` | L40S 45 min（10m 门控负对照 + 35m 适配闭环） | 10 条低速无奖轨迹可能难以充分激励高速接触摩擦非线性，导致被经典全局最小二乘增益+偏置标定追平 |
| **P2（最强具身双臂壁垒）** | **`CHAIN-B1` (`COOP-REL-COMPLIANCE`)** | **`RSS 2027`** / **`IROS 2027`** | 直击 2026 双臂闭链核心物理悖论（绝对高刚度 vs 相对 SPD 认证柔顺），零外接力传感，紧扣 `RoboTwin` 双臂硬套件 | L40S 45 min（10m 过力故障诊断 + 35m 低维残差实训） | 静态最优“绝对硬+相对软”经典 CTS 阻抗控制器可能已吃掉 80% 收益，需在多阶段（夹紧→对准→插入）动态切换任务上拉开显著差值 |
| **P3（最强系统工程与视频呈现）** | **`CHAIN-B2` (`CONTACT-SMITH-DELAY`)** | **`IROS 2027`** / **`RSS 2027`** | 攻克非光滑接触下的线性 EKF/Smith 穿墙外推错误与变延迟-执行器滞后相移振荡，天然适合 IROS 1–3 分钟高清变延迟对比视频 | L40S 45 min（15m EKF 穿墙诊断 + 30m 预估残差验证） | 需先验证在公开 3D 操作基准的物理接触速度下，EKF 穿墙误差确实显著高于低通/盲 DR，避开准静态免疫区（`VLALagBench` 教训） |

> **下一步合规动作提醒**：本报告仅完成 Stage N0 调研与 0-Token 真录用库预筛，**尚未建目录、未修改任何主台账**。若负责人批准启动其中任意一条课题，须按 `AGENTS.md §1–§2` 先同步四表台账，派发 **≥2 路不共享上下文独立检索子代理** 落盘正式 `<dir>/novelty_audit_log.json`，并通过 `audit_preflight.py` 与 SAC 代码审码后再入队 `l40s-1`（`--priority <N>`）执行 45 分钟 Tier-1 证伪。
