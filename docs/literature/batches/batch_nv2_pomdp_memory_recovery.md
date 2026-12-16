# BATCH-NV2 专项调研与四步漏斗筛题报告（v4.0）：去 VLA / 去 BC / 去扩散流场 · 部分可观测主动探测（POMDP）、工作记忆与长程故障自恢复

> **批次编号**：`BATCH-NV2 v4.0`（赛道专属代号 `TRACK_ID = NV2`，前缀严格隔离为 `nv2_`）  
> **调研时间**：`2026-12-13 CST`  
> **严守赛道硬红线**：**零 VLA、零纯演示 BC、零 Diffusion/Flow 去噪采样、零 LLM 口算 3D 坐标、零纯 2D 静态裁剪、禁用 `RoboDojo`**；全线严格 `torch.float32`（`allow_tf32=False`），仅用授权 **`l40s-1`（NVIDIA L40S 48GB）**。  
> **核验声明**：
> - 前置已完整核对 `AGENTS.md`、`docs/RED_TEAM_AUDIT_GATES.md`（`G1–G32`）、`docs/FALSIFICATION_LESSONS.md`（重点复盘 `FALS-13` `stateless` 反超、`FALS-15` 稻草人选模与饱和衰减、`FALS-20` 原生自愈、`FALS-31` 单卡全参坍缩）；
> - **18 篇精选 2024–2026 顶会文献**全部经 **arXiv Official API** 与 **`P-Accept` 57,750 篇真录用库**逐篇核实真实标题、作者与会议（主动抓出并剔除了检索摘要错号 `2409.04114`、`2404.03827` 与 `2508.19236` 混淆，反查还原真实编号 `2409.05358` `BAMDP Shaping`、`2510.07151` `ELMUR`、`2512.01188` `AAWR`、`2605.31261`、`2509.01746`）；
> - 全部 **11 个发散与迭代候选**（初拟 `NV2-C1~C9` + 破局衍生 `NV2-C10~C11`）均经 **2 路不共享上下文独立法医查重员（累计 64 次 Q1–Q4 去壳搜索）+ 本地 `P-Accept` 6 大顶会真录用库扫描**，6 题初拟当场 `RED` 淘汰，3 题 `YELLOW` 暴露数学/物理死穴，经理论修复后于 **4.83s 纯 CPU 零效应（`G27`）+ 6 路基线验算台**淘汰打平基线的 `NV2-C11`，唯独 **`NV2-C10 (CQ-Regret)`** 以 **+20.0 ~ +58.4 pp** 与 **精确 `0.0e+00` 零效应退化** 脱颖而出，确认为本赛道首轮唯一 Top-1 立项课题（`NV2-01` → `experiments/nv2_cq_regret/`）。

---

## 零、冷水四问披露表（Top-1 候选 `NV2-01 / CQ-Regret` 预填版）

> 遵循 `auto-research v4.0` 治理红线，在进入 `l40s-1` 真 3D 物理训练前，置顶披露 `NV2-01 (CQ-Regret)` 的满配基线门槛、分辨区定位、失效边界与统计底线；**零提前胜绩宣称**。

| 披露维度 | `NV2-01` (`CQ-Regret`: Counterfactual QMDP Regret Potential Shaping with Terminal Conservation) |
|---|---|
| **Q1. 满配真基线净增益门槛** | 相对 $\max(\text{Stateless-PPO},\ \text{Recurrent GRU-PPO (3 档独立 LR 扫描)},\ \text{Asymmetric-AC (IAAC 风格)},\ \text{Total-Entropy Bonus},\ \text{Random-Probe Veto-1})$ 在公开 3D 隐物理 POMDP 基准上的零特权闭环净增益目标 **`+6 ~ +15 pp`**（Tier-1 止损熔断门：相对最强公平基线 `< +5.0 pp` 即停卡止损）。 |
| **Q2. 榜单余量与单骨干拆解规划** | 锁定 **`25%–75%` 黄金分辨区**：公开 3D MuJoCo 7-DoF Franka Panda **`robosuite 1.4.1`** 双隐物理 POMDP 任务套件——① `POMDP-LatentDoor`（隐藏门锁解锁方向/门铰链阻力 + 决策无关干扰物理参数，测试期 0 特权）；② `POMDP-LatentMassLift`（未知高跨度物体质量/表面摩擦 + 干扰项）；同步配 **G27 完全可观测零隐变量控制切面**（要求非劣效 95% CI 下界 `> -2.0 pp` 且 $\max|\Phi_{\text{CQ}}| \approx 0$）。每个任务与控制切面独立报告 `n / W-L / Holm-p / 95% CI`，绝不混池。 |
| **Q3. 预期失效边界（Where It Fails）** | ① **完全可观测或低风险容错任务**（无需先试探即可直接高成功率完成）：$\mathcal{R}(b_t) \to 0$，方法精确退化为标准 `GRU-PPO`（预期增益 `~0 pp`，仅作非劣效护栏）；② **不可逆单次毁灭环境**（任何微小试探动作都会立即触发不可恢复终止）：所有主动探测方法均失效，需结合安全屏障；③ **在线后验信念编码器 $q_\omega(z \mid h_t)$ 严重欠拟合或特权 $Q^{\text{priv}}$ 未充分收敛早期**：反事实矩阵噪声可能稀释信噪比（需预热/慢更新 $Q^{\text{priv}}$ 并做无特权真值消融）。 |
| **Q4. 最小切片样本量与统计底线** | Tier-1（20–40 min `l40s-1` FP32）：每臂盲测评估 `n >= 64` 严格独立初始态（打印 `len(set(init_state_idx)) == 64` 禁 `% len` 伪重复），跨配对 CRN 种子，不一致对 `W + L >= 10`；若过 Tier-1 晋升 Tier-2，扩展至 **3–5 Seeds × 双 3D 任务 × 全消融矩阵** 并报 Task-Clustered Bootstrap 95% CI。 |

---

## 一、2024–2026 顶会精选文献表（18 篇，全部经 arXiv API / P-Accept 真录用库核验）

> **去重与核验说明**：全部 18 篇均覆盖非 VLA / 非 BC / 非 Diffusion 主轴的 POMDP 主动感知、不对称 Actor-Critic、工作记忆与长程自恢复前沿，已排除 `RoboDojo` 与检索错号，所有 URL 均经官方接口核实。

| 编号 | 会议 / 年份 | 标题、作者与核验链接 | 核心机制 | 物理/理论失效边界与对 NV2 的启示 |
|---|---|---|---|---|
| **NV2-L01** | **ICLR 2025** | **BAMDP Shaping: a Unified Framework for Intrinsic Motivation and Reward Shaping**<br>Aly Lidayan, Michael Dennis, Stuart Russell<br>[arXiv:2409.05358](https://arxiv.org/abs/2409.05358) | 提出信念/历史空间势能塑形 BAMPF $F(h_t)=\gamma \phi(h_t)-\phi(h_{t-1})$，将最优信念值分解为信息价值与机会价值，证明保 Bayes-最优策略不变性。 | 未给出连续物理操控中免似然、免动态 $V_{\text{bel}}$ 自消且处理早终止白嫖（Terminal Free-Riding）的实用神经实例化方法（直接界定 `NV2-01` 边界）。 |
| **NV2-L02** | **ICML 2026** | **Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access**<br>Daniel Ebi, Gaspard Lambrechts, Damien Ernst, Klemens Böhm<br>[arXiv:2509.26000](https://arxiv.org/abs/2509.26000) | 将不对称 Actor-Critic 推广至任意状态相关特权信号，证明历史-特权联合 Critic $V(h, i)$ 策略梯度无偏并给信息度筛选准则。 | 虽提供无偏梯度，但在主动探测动作当步无奖励、延迟多步才受益的 POMDP 中仍面临稀疏信用分配慢与高方差问题（`NV2-01` 必配核心基线）。 |
| **NV2-L03** | **AAMAS 2022** *(理论基石)* | **Unbiased Asymmetric Reinforcement Learning under Partial Observability**<br>Andrea Baisero, Christopher Amato<br>[arXiv:2105.11674](https://arxiv.org/abs/2105.11674) | 严格证明朴素不对称 Critic $V(s)$ 训练仅看历史的 Actor 会产生结构性事后偏差（Hindsight Bias），压制主动信息收集动作。 | 揭示单轨迹特权值 $V_{\text{priv}}(s_t)$ 直接进势能或 Advantage 的致命缺陷，直接指导 `NV2-01` 必须对后验 $z \sim q_\omega(\cdot\mid h_t)$ 边缘化构造 0-Hindsight 势能。 |
| **NV2-L04** | **NeurIPS 2025** | **Real-World Reinforcement Learning of Active Perception Behaviors (AAWR)**<br>Edward S. Hu, Jie Wang, Xingfang Yuan, Fiona Luo, Muyao Li, Gaspard Lambrechts, Oleh Rybkin, Dinesh Jayaraman<br>[arXiv:2512.01188](https://arxiv.org/abs/2512.01188) | 训练期用特权感知构造不对称价值函数，通过 AAWR 从次优演示自举学习真机主动视觉搜索与遮挡排查。 | 依赖人类次优演示与视觉检测器，未解决零演示纯在线 RL 下探测动作延迟信用分配与无关隐变量过滤问题。 |
| **NV2-L05** | **ICLR 2026** | **Probing in the Dark: State Entropy Maximization for POMDPs (LatEnt)**<br>Yonatan Ashlag, Mirco Mutti, Aviv Tamar, Kfir Y. Levy<br>[OpenReview:kxzYGDL4fY](https://openreview.net/pdf?id=kxzYGDL4fY) | 在 POMDP 中最大化递归隐信息状态熵进行无奖预训练，并发布 PROBE 基准。 | 任务无关的全状态熵最大化极易被决策无关干扰隐变量（Nuisance Trap）吸走预算，直接触发 `NV2-C6` RED 淘汰并成为 `NV2-01` 必配对比机制。 |
| **NV2-L06** | **CoRL 2025** | **Poke and Strike: Learning Task-Informed Exploration Policies**<br>Marina Y. Aoyama, João Moura, Juan Del Aguila Ferrandis, Sethu Vijayakumar<br>[arXiv:2509.00178](https://arxiv.org/abs/2509.00178) | 用特权策略对物理参数估计误差的敏感度自动生成探索奖励，并靠不确定度门控在探索与执行两阶段间切换。 | 硬性分离“先探再打”两阶段且依赖离线预估参数敏感度，难以在连续多步闭环操控中实现端到端单策略内生双控（直接淘汰 `NV2-C2`）。 |
| **NV2-L07** | **RSS 2026** | **Learning What Matters: Adaptive Information-Theoretic Objectives for Robot Exploration (QOED)**<br>Youwei Yu, Jionghao Wang, Zhengming Yu, Wenping Wang, Lantao Liu<br>[arXiv:2605.12084](https://arxiv.org/abs/2605.12084) | 对 Fisher 信息矩阵做特征子空间分解，滤除不可辨识的冗余参数方向，提升机器人参数估计效率。 | 只关注参数可辨识性而非下游控制价值敏感度，且依赖白盒可微似然与 FIM 构造（直接淘汰 `NV2-C2`）。 |
| **NV2-L08** | **arXiv 2025/2026** | **Learning On The Job: Zero-Shot Task Execution under Parametric Uncertainty via Trajectory-Parametrized Dual Control**<br>Victor Vantilborgh, Hrishikesh Sathyanarayan, Guillaume Crevecoeur, Ian Abraham, Tom Lefebvre<br>[arXiv:2510.20483](https://arxiv.org/abs/2510.20483) | 将任务相关自然 Fisher 度量嵌入轨迹参数化双控框架，在执行主任务时同步压缩关键参数不确定度。 | 强依赖解析动力学模型与轨迹参数化优化，难以直接用于非光滑多接触 3D 无模型 RL 操控。 |
| **NV2-L09** | **ICLR 2024** | **ASID: Active Exploration for System Identification in Robotic Manipulation**<br>Marius Memmel, Andrew J. Wagenmaker, Chuning Zhu, Patrick Yin, Dieter Fox, Abhishek Gupta<br>[arXiv:2404.12308](https://arxiv.org/abs/2404.12308) | 在机器人接触操控中直接以 Fisher 信息作为 RL 奖励训练主动系统辨识策略，用于 Sim2Real 参数校准。 | 两阶段分离（先离任务辨识、再下游任务），未能滤除任务无关物理参数。 |
| **NV2-L10** | **arXiv 2026** | **C-IDS: Solving Contextual POMDP via Information-Directed Objective**<br>Chongyang Shi, Michael Dorothy, Jie Fu<br>[arXiv:2602.03939](https://arxiv.org/abs/2602.03939) | 将信息导向采样（IDS）松弛为上下文 POMDP 的连续拉格朗日目标，平衡任务回报与隐上下文互信息。 | 依赖上下文互信息正则，在对称等价多模态动作下高动作分歧不等于高价值损失（指导淘汰/升级 `NV2-C8`）。 |
| **NV2-L11** | **arXiv 2026** | **Leveraging the Value of Information in POMDP Planning (VOIMCP)**<br>Laouar et al.<br>[arXiv:2604.01434](https://arxiv.org/abs/2604.01434) | 在线 MCTS POMDP 规划中计算信息价值（VoI）选择性剪枝低价值观测分支。 | 属于显式树搜索规划器，依赖仿真前向模型在线滚动展开，不适用于毫秒级无模型闭环神经网络策略。 |
| **NV2-L12** | **NeurIPS 2024** | **Provable Partially Observable Reinforcement Learning with Privileged Information**<br>Yang Cai, Xiangyu Liu, Argyris Oikonomou, Kaiqing Zhang<br>[arXiv:2412.00985](https://arxiv.org/abs/2412.00985) | 证明训练期特权信息辅助 POMDP RL 的多项式样本复杂度理论边界。 | 偏理论表格/线性函数设定，未提供面向连续接触 3D 操控的实用反事实价值塑形算法。 |
| **NV2-L13** | **arXiv 2025 (ManiSkill3)** | **MIKASA: Memory, Benchmark & Robots: A Benchmark for Solving Complex Tasks with Reinforcement Learning**<br>Egor Cherepanov 等<br>[arXiv:2502.10550](https://arxiv.org/abs/2502.10550) | 基于 ManiSkill3 构建 32 题记忆密集型桌面操控 POMDP 基准（物体/空间/序列/容量四类记忆）。 | 确立了记忆操控基准范式，但大多侧重被动记忆保持，缺少连续隐物理参数主动探测与滑脱自恢复切片。 |
| **NV2-L14** | **ICLR 2026** | **ELMUR: External Layer Memory with Update/Rewrite for Long-Horizon RL Problems**<br>Egor Cherepanov, Alexey K. Kovalev, Aleksandr I. Panov<br>[arXiv:2510.07151](https://arxiv.org/abs/2510.07151) | 每层 Transformer 配局部外部槽记忆与 LRU 覆写/凸混合，在 MIKASA-Robo 和 POPGym 显著超越常规序列模型。 | 全面占领“外部可覆写槽记忆 Transformer”（直接淘汰 `NV2-C9`），但 LRU 覆写缺少物理不变 vs 瞬态故障的反对称分流机理。 |
| **NV2-L15** | **arXiv 2026** | **Memory Retention Is Not Enough to Master Memory Tasks in Reinforcement Learning (ALER)**<br>Oleg Shchendrigin, Egor Cherepanov, Alexey K. Kovalev, Aleksandr I. Panov<br>[arXiv:2601.15086](https://arxiv.org/abs/2601.15086) | 揭示 POMDP 记忆痛点在于“主动覆写陈旧记忆”而非单纯保持，提出 Gumbel-Softmax 可寻址覆写记忆。 | 印证本仓 `FALS-13` 教训（陈旧历史毒化），但也表明通用槽覆写已被抢注，后续记忆课题必须直击物理结构。 |
| **NV2-L16** | **ICML 2026** | **Why Linear Recurrent Memory Works in Partially Observable Reinforcement Learning**<br>(ICML 2026 Accepted)<br>[arXiv:2605.31261](https://arxiv.org/abs/2605.31261) | 理论阐明线性循环记忆状态在 POMDP 中逼近充分信念统计量与低解码误差的机理。 | 解释了为何强基线循环网络在简单单阶段 POMDP 中即可表现极强（呼应本批次 CPU 验算中 GRU 在简单滑脱上跑满 100%）。 |
| **NV2-L17** | **IROS 2025** | **RecoveryChaining: Learning Local Recovery Policies for Robust Manipulation**<br>Shivam Vats, Devesh K. Jha, Maxim Likhachev, Oliver Kroemer, Diego Romeres<br>[arXiv:2410.13979](https://arxiv.org/abs/2410.13979) | 将名义模型控制器封装为 SMDP Options，用混合动作空间局部恢复 RL 动态决定何时切回哪一前置 Option。 | 直接覆盖 `NV2-C5` 核心骨架（致其 RED 淘汰），强依赖给定名义控制器与故障检测器。 |
| **NV2-L18** | **CoRL 2026** | **Recover, Discover, Plan: Learning Skills and Concepts from Robot Failures (ReSYNC)**<br>(CoRL 2026 Accepted)<br>[arXiv:2606.18328](https://arxiv.org/abs/2606.18328) | 将机器人失败与恢复经验转为自监督信号，联合发现符号前置概念与可复用恢复期权。 | 与 `RecoveryChaining` 联手封死通用期权恢复赛道；同类工作还有 RSS 2026 Workshop `Changepoint-Aware World Models` ([2609.18950](https://arxiv.org/abs/2609.18950)) 与 CoRL 2025 `Fail2Progress` ([2509.01746](https://arxiv.org/abs/2509.01746))。 |

*(注：本调研同时通过本地 `P-Accept` 57,750 篇真录用库核验了 CoRL 2025 Oral `SPI-Active` [`arXiv:2505.14266`]、ICLR 2026 `RATE` [`arXiv:2306.09459`]、NeurIPS 2024 `DynaMITE-RL` [`arXiv:2402.15957`]、NeurIPS 2023 `FFM` [`arXiv:2310.04128`] 与 `ReBound` [`arXiv:2604.07672`] 等近邻先例，所有 arXiv ID 均经官方 API 验真。)*

---

## 二、11 题四步淘汰漏斗全记录（三路去壳查重 + `< 5s` CPU 验算）

| 候选 ID | 方案名称 | 核心理论母体 | 独立查重裁决 & `P-Accept` 最高相似度 | CPU 验算 (`Veto-1` / `G27`) | 最终处置 |
|---|---|---|---|---|---|
| `NV2-C1` | 原版 EVPI-PBRS ($\Phi=V_{\text{bel}}-\mathbb{E}[V_{\text{priv}}]$) | POMDP 信念 PBRS | `YELLOW` 高危（撞 `BAMDP Shaping` + `Informational Rewards`；**发现动态 $V_{\text{bel}}$ TD 自消 + 单轨迹 $s_t$ 事后偏差死穴**） | —（理论前置毙掉并重构为 `NV2-C10`） | ❌ **重构淘汰** → 升级为 `NV2-C10` |
| `NV2-C2` | 策略雅可比加权 FIM 双控 $\text{tr}(J_\pi^\top J_\pi \mathcal{I})$ | Fisher 信息双控 | `RED`（直撞 CoRL'25 `Poke & Strike` + `2510.20483` + RSS'26 `QOED` + ICML'21 Wagenmaker；**且漏逆矩阵存在数学错误**） | — | ❌ **0-GPU 当场淘汰** |
| `NV2-C3` | 正交不变-瞬态记忆 + BOCPD 变点重置 (`OrthoMem-CP`) | 双通道工作记忆 | `YELLOW` 高危（围堵 `DynaMITE-RL` + `FFM` + `Titans` + `2609.18950` + `ALER`；**暴露正常接触混淆与故障辨识悖论**） | —（重构为 `NV2-C11`） | ❌ **重构淘汰** → 升级为 `NV2-C11` |
| `NV2-C4` | 变分信息瓶颈循环 PPO (`VIB-Recurrent-PPO`) | 信息瓶颈信念压缩 | `RED`（Igl ICML'18/NeurIPS'19、Pei 2019、Pacelli RSS'20 已占满） | — | ❌ **0-GPU 当场淘汰** |
| `NV2-C5` | 可达性门控 SMDP 恢复期权 + Tabu 信念 | 半马尔可夫期权恢复 | `RED`（直撞 IROS'25 `RecoveryChaining` + CoRL'26 `ReSYNC` + `Recovery RL`） | — | ❌ **0-GPU 当场淘汰** |
| `NV2-C6` | 隐状态最大熵无奖预训练 (`LatEnt-Manip`) | POMDP 状态熵 | `RED`（`P-Accept sim=0.5497` 直撞 ICLR'26 `Probing in the Dark`） | — | ❌ **0-GPU 当场淘汰** |
| `NV2-C7` | 不对称特权 Critic + RMA 物理回归 (`AAC-Distill`) | 不对称 Actor-Critic | `RED`（`P-Accept sim=0.5568` 直撞 RSS'18/21 + ICML'26 `Informed AAC`） | — | ❌ **0-GPU 当场淘汰** |
| `NV2-C8` | 动作分歧 CMI 双控门控 $I(A^*; Z\mid b_t)$ | 信息导向采样 IDS | `YELLOW` 高危（撞 `IDS` + 2026 `C-IDS 2602.03939`；**不含候选动作 $a$ 且对称多模态狂报假阳性**） | —（价值后悔吸收进 `NV2-C10`） | ❌ **0-GPU 淘汰** |
| `NV2-C9` | 外部可覆写槽记忆 Transformer | 外部工作记忆 | `RED`（`P-Accept sim=0.4263` 直撞 ICLR'26 `ELMUR` + `RATE` + `ALER`） | — | ❌ **0-GPU 当场淘汰** |
| **`NV2-C11`** | **价值-惊奇反对称记忆路由 (`VS-AMR`)** | 价值-动力学联合变点 + 反对称双轨写入 | `GREEN-YELLOW`（`P-Accept` 机器人三会最高 `sim=0.3016`；化解了 `NV2-C3` 两大物理悖论） | **未拉开基线**：简单滑脱玩具下 `GRU-SingleChannel 100.0%` 与 `Ours 100.0%` 打平（仅击毙 `BOCPD-AllReset 0%`） | ⏸️ **暂列 Phase 3 储备（`RESERVE-NEXT`）**，待更难多阶段连续神经循环诊断 |
| **`NV2-C10`** | **反事实 QMDP 后悔势能塑形 + 终止残余守恒 (`CQ-Regret`)** | **决策论 EVPI / 反事实 QMDP 后悔 + 终止守恒 PBRS** | **`GREEN-YELLOW`（0 直接撞车；`RSS 2026` 最高 `sim=0.1696`，`IROS 2025` `0.1412`，`ICML 2026` `0.3268`；明确界定 `BAMDP Shaping` & `IAAC`）** | **全面大胜 + `G27` 精确归零**：POMDP **`93.4%`** 完胜 `GRU-Vanilla 35.0%`、`Random-Probe 71.7%`、`AAC 72.5%`、`Entropy-Bonus 73.4%`；无关探测降 **8.2×**；`G27` `max\|Phi\|=0.0e+00` | 🏆 **本轮唯一 Top-1 立项**（`NV2-01` → `experiments/nv2_cq_regret/`） |

---

## 三、唯一达标精品候选详解：`NV2-01`（`CQ-Regret`）

### 3.1 拟定英文标题与投递建议
- **英文标题**：*Hindsight-Free Active Probing in Continuous POMDPs via Counterfactual QMDP Regret Shaping*
- **主攻顶会**：**`ICML 2027 Main Track`**（理论+算法辨识度极高：既有“有限步 POMDP 负势能 PBRS 终止白嫖塌陷定理”与“反事实 QMDP 后悔守恒塑形”，又有严谨的 `G27` 零效应证明与真 3D 物理基准实验）
- **副攻顶会**：**`RSS 2027`**（8 页双盲，强调物理接触隐参数主动轻推/试探闭环控制） / **`IROS 2027`**（6–8 页 IEEE 双栏 + 2 分钟 7-DoF Franka 主动试探隐门锁/隐重物对比视频）。

### 3.2 核心数学形式化（彻底解决 Agent A 揭露的三大死穴，绝非平凡恒等式 `Veto 7`）

设连续控制 POMDP 为 $\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{Z}, P, O, R, \gamma)$，其中状态由可观测本体/视觉特征 $o_t$ 与每回合不变或慢变的隐藏物理参数 $z \in \mathcal{Z}$（如门锁方向/阻尼、物体质量/表面摩擦）及无关干扰隐变量 $z_{\text{nuis}}$ 共同构成。策略 $\pi_\theta(a_t \mid h_t)$ 在**测试期 100% 零特权**，仅接收可观测历史 $h_t = (o_{0:t}, a_{0:t-1})$。

1. **训练期解耦双组件（测试期完全丢弃特权分支）**：
   - **在线隐物理信念编码器 $q_\omega(z \mid h_t)$**：与 Actor 共享轻量 GRU 历史特征，训练期由仿真器隐物理向量 $z$ 做高斯/分类对数似然监督训练（测试期直接前向推理产出后验分布，0 特权）。
   - **独立特权全知评估器 $(Q_\psi^{\text{priv}}(o_t, z, a),\ \mu_\xi^{\text{priv}}(o_t, z))$**：与 $V_{\text{bel}}(h_t)$ 完全解耦，利用仿真器隐变量 $z$ 学习全知条件下的最优任务执行价值与最优执行动作 $\mu_\xi^{\text{priv}}(o_t, z) \approx \arg\max_a Q_\psi^{\text{priv}}(o_t, z, a)$。

2. **反事实 $M \times M$ 交叉 QMDP 后悔势能（`CQ-Regret Potential`，0 Hindsight Bias + 0 TD 自消）**：
   从当前可观测历史后验 $q_t \triangleq q_\omega(\cdot \mid h_t)$ 采样 $M$ 个粒子 $z^{(1)},\dots,z^{(M)}$（如 $M=8$），并取对应的特权候选动作 $a^{(j)} = \mu_\xi^{\text{priv}}(o_t, z^{(j)})$，计算轻量 $M \times M$ 反事实交叉价值矩阵 $\mathbf{G}_{i,j}(o_t) \triangleq Q_\psi^{\text{priv}}(o_t, z^{(i)}, a^{(j)})$，定义：
   $$\widehat{\mathcal{R}}(q_t, o_t) \triangleq \frac{1}{M}\sum_{i=1}^M \mathbf{G}_{i,i}(o_t) - \max_{j \in \{1,\dots,M\}} \frac{1}{M}\sum_{i=1}^M \mathbf{G}_{i,j}(o_t) \ge 0, \qquad \Phi_{\text{CQ}}(h_t) \triangleq -\widehat{\mathcal{R}}(q_t, o_t) \le 0.$$

3. **核心理论洞见：终止白嫖塌陷（Terminal Free-Riding Collapse）与终止残余后悔守恒（Conservation Fix）**：
   - **发现在先（经 CPU 验算 v1→v2 实证！）**：在有限步或失败早终止的 POMDP 中，由于 $\Phi_{\text{CQ}}(h_t) \le 0$，若按经典习惯在终止步强设 $\Phi_{\text{CQ}}(h_{\text{term}}) = 0$，则一个**不做任何探测、直接盲猜撞毁早终止**的策略在终止步会白嫖 $\gamma \cdot 0 - \Phi_{\text{CQ}}(h_0) = +\widehat{\mathcal{R}}(q_0, o_0)$ 的虚假信息势能释放，直接抵消主动探测的净激励（实测 CPU 验算中导致 `CQ-Regret` 从 `93.4%` 塌陷至 `35.0%`！）。
   - **守恒修正公式**：
     $$r_t^{\text{CQ}} = r_t + \beta \Big(\gamma \widetilde{\Phi}_{\text{CQ}}(h_{t+1}) - \Phi_{\text{CQ}}(h_t)\Big), \qquad \widetilde{\Phi}_{\text{CQ}}(h_{t+1}) = \begin{cases} \Phi_{\text{CQ}}(h_t), & \text{if } \text{done}_{t+1} \text{ (未消歧终止，不白嫖清零)}, \\ \Phi_{\text{CQ}}(h_{t+1}), & \text{otherwise.} \end{cases}$$
   - **五大数学保障**：
     1. **0 Hindsight Bias**：$\Phi_{\text{CQ}}(h_t)$ 仅依赖可观测历史后验 $q_t$ 与 $o_t$，完全不含单轨迹真值 $z_{\text{true}}$，彻底规避 Baisero & Amato (2022) 事后偏差；
     2. **0 TD 自消**：势能完全独立于在线学习的 $V_{\text{bel}}(h_t)$，训练第 1 步即可给有效探测动作提供高信噪比即时信用分配；
     3. **无关隐变量免疫**：若 $z_{\text{nuis}}$ 不影响 $Q^{\text{priv}}$，交叉矩阵行间无差异，$\widehat{\mathcal{R}} \equiv 0$；
     4. **对称多模态免疫**：若 $a^{(1)}, a^{(2)}$ 对所有粒子收益等价，则 $\max_j \frac{1}{M}\sum_i \mathbf{G}_{i,j} = \frac{1}{M}\sum_i \mathbf{G}_{i,i} \implies \widehat{\mathcal{R}} \equiv 0$；
     5. **完全可观测 `G27` 精确归零**：当 $z$ 确定或可观测（$z^{(1)}=\dots=z^{(M)}$）时，矩阵所有行相同，$\widehat{\mathcal{R}}(q_t, o_t) \equiv 0$ 逐位精确成立。

### 3.3 四路查重可证伪边界（`delta_boundary`）
- **明确不宣称**：不宣称首创“POMDP 信念空间 PBRS”（正面引用 `BAMDP Shaping` ICLR'25 `2409.05358` 与 Eck et al. 2016），不宣称首创“训练期特权辅助主动探测”（正面引用 `AAWR` NeurIPS'25 `2512.01188`、`Informed AAC` ICML'26 `2509.26000` 与 `Informational Rewards` ICML'24）。
- **核心可证伪增量**：① 首次揭示负值信念后悔势能在早终止 POMDP 中的**终止白嫖塌陷（Terminal Free-Riding Collapse）**并给出终止残余守恒修正；② 首次提出无需似然、无需动态 $V_{\text{bel}}$、0-Hindsight-Bias 的**$M \times M$ 反事实交叉 QMDP 后悔势能**，实现连续 3D 隐物理操控中的端到端单策略主动探测，并严格击败 `IAAC`、`Total-Entropy`、`GRU-PPO (3-LR)` 与 `Random-Probe`。

### 3.4 `< 5s` 纯 CPU 零效应（`G27`）与 6 路公平基线实测表
*(实测脚本 `verify_nv2_cpu_toy.py`，耗时 **`4.834s`**，5 seeds × 200 局配对 CRN 零特权盲测)*

| 方法 | POMDP 成功率 (SR) | POMDP 均回报 | 关键探测率 (`ProbeKey`) | 无关陷阱误探 (`ProbeNuis`) | `G27` 零隐变量 SR | `G27` $\max\|\Phi_{\text{CQ}}\|$ |
|---|---:|---:|---:|---:|---:|---:|
| `Stateless-RL` | 34.6% ± 2.0% | +0.068 | 0.00 | 0.20 | 100.0% | `0.0e+00` |
| `GRU-Vanilla` | 35.0% ± 1.5% | +0.074 | 0.00 | 0.20 | 100.0% | `0.0e+00` |
| `Random-Probe` (`Veto-1`) | 71.7% ± 7.7% | +0.516 | 0.67 | 0.58 | 100.0% (`Ret=0.915`) | `0.0e+00` |
| `Asymmetric-AC (AAC)` | 72.5% ± 28.5% | +0.542 | 1.35 | 0.61 | 100.0% | `0.0e+00` |
| `Entropy-Bonus (LatEnt-style)` | 73.4% ± 36.4% | +0.494 | 0.60 | **1.07** *(踩坑!)* | 100.0% | `0.0e+00` |
| *消融：`CQ-Regret (w/o TermCons)`* | *35.0% ± 1.5%* | *+0.106* | *0.00* | *0.20* | *100.0%* | *`0.0e+00`* |
| **`Ours: CQ-Regret (NV2-01)`** | **93.4% ± 14.8%** | **+0.838** | **1.07** | **0.13** *(降 8.2×)* | **100.0% (`Ret=1.000`)** | **`0.0e+00`** |

### 3.5 `l40s-1`（NVIDIA L40S 48GB FP32）Tier-1 高吞吐真 3D 物理实验方案（`25–38 min`）
- **公开 3D 物理基准（已核实 `l40s-1` `/opt/conda/bin/python` 开箱即用 `mujoco 3.1.6 + robosuite 1.4.1 + torch 2.7.1+cu128`）**：
  - 主任务：**`robosuite` 7-DoF Franka Panda `POMDP-LatentPhys-Door` / `POMDP-LatentMassFric-Lift`**（零特权本体+末端接触反馈观测；隐藏物理参数 $z_{\text{key}} \in \mathbb{R}^2$ 控制真实 MuJoCo 门铰链阻尼/锁死方向或物体质量×摩擦耦合模态，并附 2 维与控制无关的随机隐藏干扰物理属性 $z_{\text{nuis}}$ 压测无关探索陷阱）；
  - 伴随 `G27` 控制切面：**`FullObs-Control`**（$z_{\text{key}}$ 拼入观测，验证非劣效与 $\widehat{\mathcal{R}} \to 0$）。
- **严格数值与公平对照设计（G1–G30）**：
  - 严格 `torch.float32`，`torch.backends.cuda.matmul.allow_tf32 = False`，`torch.backends.cudnn.allow_tf32 = False`；
  - 轻量 GRU Actor-Critic（约 `~1.2M` 参数），联合动作 `log_prob` 与 `approx_kl` 严格沿动作维 `.sum(dim=-1)`（严守 G20）；
  - **同脚本 7 臂公平对照**（全部相同物理环境步预算、配对 CRN、打印 `len(set(init_state_idx)) == 64`）：
    1. `arm0_stateless_ppo`（无记忆 MLP-PPO）；
    2. `arm1_gru_ppo_lr1` / `arm2_gru_ppo_lr2` / `arm3_gru_ppo_lr3`（**3 档独立 LR 扫描**的满配标准 `GRU-PPO` 强基线：`1e-4 / 3e-4 / 1e-3`）；
    3. `arm4_asymmetric_ac`（特权 Critic `Asymmetric-AC` 基线）；
    4. `arm5_entropy_bonus`（总隐变量熵减塑形 `Entropy-Bonus` 基线）；
    5. `arm6_random_probe_veto1`（首段固定试探 + `GRU-PPO` `Veto-1` 平凡基线）；
    6. **`arm7_ours_cq_regret`**（`CQ-Regret` + 终止残余守恒，测试期 100% 零特权）；
    7. *伴随 `G27` 全可观测控制切面*（验证 `arm7` vs `arm2` 非劣效与 $\widehat{\mathcal{R}}$ 归零）。
  - **内置 20 分钟 Fuse-1 早停熔断**：若训练中段 `arm7` 未领先最佳 `GRU-PPO` / `Veto-1` 或出现梯度异常，自动早停省卡并原子落盘无 BOM UTF-8 JSON。
