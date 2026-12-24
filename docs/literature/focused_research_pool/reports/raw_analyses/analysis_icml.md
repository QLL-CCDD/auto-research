# ICML 2025/2026 Oral & Spotlight 具身智能、机器人控制与强化学习高分论文实证剖析报告

> **语料范围**：共完整剖析 **15 篇**一手 PDF 提取正文（**3 篇 ICML 2025 Oral + 5 篇 ICML 2025 Spotlight + 7 篇 ICML 2026 Spotlight**），全部属于具身操作、连续控制、安全 RL、规划与缩放方向，且绝大多数为**中小算力团队可复现**的工作（0 篇从头训练 3B+ 基模）。  
> **严格筛选口径复核（15/15 全部合规，0 篇剔除）**：逐篇核查确认——① **0 篇**纯地图/导航/SLAM；② **0 篇**依赖真实灵巧手硬件或触觉/力控等现实特殊外接设备（仅 DAWN 的 Adroit 与 SimbaV2 的 MyoSuite 为标准纯仿真基准；所有 7 篇带真机的论文均仅使用常规机械臂+二指夹爪+普通 RGB/RGB-D 相机或普通差速小车，PACT 仅在训练期用现成 3D 视觉估位姿、测试期零外设）；③ **0 篇**纯 VLA 从头大算力预训练（仅 PACT 在主表用 LoRA 对开源 RDT-1B/$\pi_{0.5}$ 做后训练安全对齐以证通用性，核心机理与全部消融均在轻量 DP 上完成）。全部 15 篇均严格纳入核心实证统计。  
> **数据完整性声明**：语料 `.txt` 提取了各论文前 11 页（上限 34,000 字符），涵盖完整摘要、全部图注、引言、方法、理论与核心实验；个别论文第 9 页末尾的独立 Limitations 段落在截断线之后，表中已如实标注为“正文 Remark/假设控界（尾页截断）”，所有结论均 100% 源自已读原文，零臆测。

---

# 板块 A：通用具身/机器人高分论文实战经验（跨会议可复用）

## 1. 逐篇一手证据总表（全部 15 篇全覆盖）

| # | 简称 / 年份 / Tier / 机构 | 核心问题与算力门槛 | Benchmark / 环境数 / 真机 | 正文主图表数 & Figure 1 定调 | 实验推进的 RQ 逻辑链 | 关键消融与“果断剪枝/放附录” | Limitations / 边界控界方式 |
|---|---|---|---|---|---|---|---|
| 1 | **TD-Flow** (`j6H7c3aQyb`)<br>ICML 2025 **Oral**<br>Meta FAIR / Mila / McGill | **长视距几何视距模型（GHM）训练方差爆炸**。将 Bellman 线性结构直接嵌入 Flow Matching 概率路径（`TD²-CFM` / `TD²-DD`）。<br>**算力**：离线 ExoRL 10M transitions，UNet/ResMLP，3M grad steps，BS=1024，**单卡级**。 | **纯仿真（0 真机）**<br>DMC 4 域（Maze, Walker, Cheetah, Quadruped）共 22 任务（19 评测任务）+ FB 行为基模 GPI 规划；3 seeds。 | 约 2+ 图 / 2+ 表（文本前 8 页见 Fig 1–2, Tab 1–2）。<br>**Fig 1**：三列机制对比示意图（TD-CFM 路径交叉 vs Coupled 耦合 vs TD²-CFM 直接步进求速度场），一图讲透“为何降方差”。 | ① 诊断理论预言：Pointmass Loop 视距 $(1-\gamma)^{-1}\in\{5..100\}$ 阶梯验 $\gamma^2$ 方差爆炸（MSE 差 4 个数量级）→ ② 4 域 19 任务三轴全评（EMD / Norm NLL / Value MSE）→ ③ 曲线 vs 直线概率路径敏感性 → ④ 接 FB 基模做下游 GPI 规划。 | **正文核心**：保留 3 种 TD-Flow 变体 + 2 种 Diffusion 变体 + GAN/VAE 强基线，以及直/曲路径对照。<br>**放附录**：伪代码、完整超参/网络结构（Appx C）、全部定理证明（Appx B, E）。 | 理论显式声明假设“单步优化精确 + 前一步概率路径一致”；在 Theorem 1 后坦承 $n=0$ 时三算法轨迹不同，并在定理 5/6 给补充条件（尾页截断）。 |
| 2 | **Sparse DRL** (`mIomqOskaa`)<br>ICML 2025 **Oral**<br>NTU / Mila / Oxford | **深度 RL 模型缩放壁垒（SimBa 超 17M 参数性能崩塌）**。仅用初始化**一次性随机剪枝**（Erdős-Rényi 静态稀疏）突破 208M 缩放墙。<br>**算力**：SimBa 4.5M–208M，1M–2M env steps，DMC/Visual/Streaming，**单卡级**。 | **纯仿真（0 真机）**<br>DMC Hard 4 最难任务（Humanoid Walk/Run, Dog Trot/Run）× 2 算法（SAC/DDPG）+ Visual RL（2 任务）+ Streaming RL；5 seeds。 | **13 图 / 0 表**（纯曲线与诊断热图制胜）。<br>**Fig 1**：**反常识缩放暴击曲线**——17M→208M，虚线（稠密网络）全线暴跌，实线（稀疏网络）持续攀升。 | ① 缩放现象确立（宽/深/联合缩放 + 模型大小×稀疏度 0.1–0.9 网格）→ ② **四维神经病理法医解剖**（4.1 Srank 表征秩、4.2 Dormant Ratio/梯度范数/Reset 诊断、4.3 参数范数与 Simplicity Bias、4.4 梯度协方差冲突矩阵）→ ③ 跨范式泛化（Visual RL + Streaming RL + 对比 SparseInit）。 | **正文核心**：Reset 当作“诊断工具”而非必选项（证明稀疏后 Reset 反而微降）；对比固定掩码 vs 可训练零初始化（SparseInit）。<br>**放附录**：相关工作全综述（Appx A）、单任务明细与超参（Appx B）。 | 明确边界：默认小网络（4.5M）在高稀疏度下会因可学习参数不足而掉点，给出实用法则“先放大总规模再配高静态稀疏”（尾页截断）。 |
| 3 | **MICE** (`nq5bt0mRTC`)<br>ICML 2025 **Oral**<br>上海交大 | **安全/约束 RL（CRL）训练期持续违约**。诊断出根因是**Cost Critic 低估偏差**；提出“闪光灯记忆（KNN 伪计数）”生成内在代价 + 自适应偏差修正 $\beta$ + 信任域对齐。<br>**算力**：标准 MLP + 高斯随机投影 + KNN，1e7 steps，**单卡级**。 | **纯仿真（0 真机）**<br>Safety Gym（4 导航任务：Point/Car × Goal/Circle）+ Safety MuJoCo（4 速度约束任务）；6 seeds。 | **7 图 / 0 表**。<br>**Fig 1**：闭环机理架构图（高代价区低估→闪光灯记忆→伪计数内在代价→信任域外内联合 Critic）。<br>**Fig 2**：先给 CPO/PIDLag 普遍存在负偏差的铁证。 | ① 现象实证：先测 CPO/PIDLag 的估计代价减真值（1000 ep MC）暴露普遍低估 → ② 主战场：Safety Gym & Safety MuJoCo 奖励+代价双曲线对比（对阵 PIDLag/CUP/Saute/Simmer）→ ③ 机理闭环：测 MICE 偏差收敛至 0 → ④ 消融：换成固定常数（3/5/15）反而掉点+违约 + 不同阈值鲁棒性 + KNN 的 $k$ 敏感度。 | **正文核心**：剔除固定常数替代、多阈值、$k$ 敏感度。<br>**放附录**：MICE-CPO / MICE-PIDLag 优化细节（Appx A）、所有证明（Appx B）、更多基线与复杂任务及 TD3-cost 对比（Appx C.3）。 | 收敛定理（Thm 4.5）诚实沿用有限 MDP 查表标准假设，并将连续高维下的最优 $Q^*$ 明确说明用当前策略蒙特卡洛折扣代价近似（尾页截断）。 |
| 4 | **SimbaV2** (`kfYxyvCYQ4`)<br>ICML 2025 **Spotlight**<br>KAIST / Sony AI / UT Austin | **深度 RL 模型与算力（UTD）缩放不稳定**。用“超球面特征+权重归一化（去权重衰减、用 LERP 替残差）+ 分布 Critic + 奖励方差缩放”统一稳住特征/权重/梯度三范数。<br>**算力**：默认 5M 参数，1M env steps，UTD=2/8，**单卡级**。 | **纯仿真（0 真机）**<br>**57 个在线连续控制任务**（MuJoCo 5, DMC-Easy 21, DMC-Hard 7, MyoSuite 10, HumanoidBench 14）+ D4RL 离线；3–多 seeds + 95% CI + Welch t 检验。 | **7 图 / 2 表**。<br>**Fig 1**：**算力-性能 Pareto 暴击图**（UTD=1 的 SimbaV2 干翻 UTD=8 的 Simba/BRO 和 TD-MPC2）。<br>**Fig 2**：总榜雷达/柱状速览。 | 严格四段式：① **优化动力学分析**（Fig 4 追踪 Return + 特征/参数/梯度范数 + Encoder/Predictor 有效学习率 ELR 分化）→ ② **三维缩放分析**（宽度 128→1024、深度 $L=1\to8$、算力 UTD 1→8 且对比 w/ & w/o Reset）→ ③ **57 任务大统考**（低 UTD 与高 UTD 分表）→ ④ **全组件设计消融（Tab 2）**。 | **正文核心**：用 57 任务中提炼出的两个最难子集（DMC-Hard 7 + HBench-Hard 5）做全部缩放和动力学解剖，避免在 57 个任务上盲目做消融烧卡！<br>**放附录**：黎曼回缩解释（Appx A）、完整超参（Appx C）、只给 Simba 加分布 Critic 的反证消融（Appx H.1）。 | Tab 1 极其诚实标注哪些论文无原始样本 CI 只能近似（`†`）；承认 DMC-Hard 在 $L=4$ 后饱和受限于任务复杂度而非架构（尾页截断）。 |
| 5 | **Bundle-mCBF** (`mwSBIlNLdQ`)<br>ICML 2025 **Spotlight**<br>上海交大 / 东南大学 | **仅靠局部有噪传感器学习未知动力学并保证安全**。用微分几何纤维丛 $\pi: E\to M$ 统一状态、测量与约束，提出测量自适应 CBF（mCBF）+ 神经 ODE + 群对称降维。<br>**算力**：3 层小 MLP（128-64-32），**单卡 RTX 3090**。 | **纯仿真（0 真机）**<br>Genesis 物理引擎 3 任务（软体蠕虫 MPM 避障、7-DOF Franka 臂避障、四旋翼 3D 避障）；10 独立训练 runs，测试 300–500 trials。 | **3 图 / 2 表**。<br>**Fig 1**：三任务 3D 物理场景与轨迹/障碍直观图（直观展示几何安全边界，不靠花哨模型框图）。 | ① 跨 4 大类 12 个强基线的综合对比（9 项指标兼顾任务 SR/路径长与安全裕度/违约率 CSR）→ ② 收敛速度与方差曲线（Fig 2）→ ③ 噪声阶梯 $\sigma\in[0.1,0.3]$ 鲁棒性退化曲线（Fig 3）→ ④ 三核心模块消融（去纤维丛/去 mCBF/去 Lie 对称，Tab 2）。 | **正文核心**：只消融 3 个核心架构支柱。<br>**放附录**：与主流流形学习不做误导性直比的说明（Appx F）、全证明（Appx A–B）、传感器噪声形态/固定 vs 自适应丛维度消融（Appx E）。 | 在 Section 5.1 主动控界解释为何不与无关几何深度学习硬比；消融坦承 Lie 对称仅是锦上添花（去后 96.3%→85.7%），非核心支柱。 |
| 6 | **LipsNet++** (`KZo2XhcSg6`)<br>ICML 2025 **Spotlight**<br>清华 / 北科大 / JHU | **真实控制中 RL 策略动作高频抖动**。链式求导拆解出两大独立根因（观测噪声 + 策略非平滑），提出“FFT 可学习频域滤波层 + 雅可比正则 Lipschitz 控制层”，无推理期雅可比开销。<br>**算力**：轻量网络 + FFT，**单卡级**。 | **仿真 + 真机**<br>① Double Integrator（解析控制，INFADP）；② DMC 4 任务（TD3）；③ **实体差速小车** 4 避障/跟踪场景（DSAC），含 10×/20× 放大噪声。 | **13 图 / 1 表**（含物理实车抓拍与频谱热图）。<br>**Fig 1**：极简概念替换图——直接用 LipsNet++ 替换 Actor 的 MLP，抖动动作变平滑。 | ① **最简解析载体解剖**（Double Integrator：动作包络、单轨迹连续性、FFT 频谱、噪声梯度 0→0.3 下 TAR/AFR 曲线 + 六维雷达图）→ ② **标准 3D 基准验证**（DMC 4 任务噪声下 TAR/AFR）→ ③ **真机多场景与可解释性**（实体小车 4 场景 + 噪声阶梯 + 可视化滤波器矩阵 $H$ 证明自动抓低频去高频）。 | **正文核心**：正文留现象、性能/平滑双轴曲线与频谱可解释证据。<br>**果断放附录**：双模块消融（Appx E）、$\lambda_k/\lambda_h/N$ 超参敏感度（Appx F–G）、前向/反向耗时（Appx H）、与奖励惩罚法对比（Appx K）。 | 显式给出近似误差定理（Thm 3.2）并在 PyTorch 封装中做成 3 行即插即用模块；在 DMC 上坦承 $\lambda_k/\lambda_h/N$ 需按任务调（尾页截断）。 |
| 7 | **STAR** (`n1cqQK4hhC`)<br>ICML 2025 **Spotlight**<br>哈工大(深圳) / 华为诺亚 | **离散技能抽象（VQ-VAE）码本塌缩 + 长程技能因果组合差**。引入旋转增强梯度流（RaRSQ）保留角度几何关系 + 自回归因果技能 Transformer（CST）+ 连续偏置精修。<br>**算力**：轻量 16-code 残差 VQ + 小型 Transformer，**单卡级**。 | **仿真 + 真机**<br>LIBERO 5 suites（130 任务）+ MetaWorld MT50（50 任务）+ **2 个真机长程任务**（抽屉 3 步、双物体放置 2 步，各 10 trials）；仿真 3 seeds × 50 ep。 | **5 图 / 4 表**。<br>**Fig 1**：上下对照原理图——Naive VQ 的 STE 相同梯度致码本塌缩 vs RaRSQ 旋转梯度拉开嵌入几何分布。 | ① 大规模跨基准主榜（LIBERO 5 suites 对阵 VLA/IL/LVM + MetaWorld MT50）→ ② **机理直击**（Fig 4 码本利用率 16/16=100% 均匀分布 vs Naive VQ 7/16=43.8% 塌缩）→ ③ **$2\times 2$ 正交消融**（w/o AR / w/o Rotation / w/o Both）→ ④ 真机分阶段成功率（Tab 3–4）。 | **正文核心**：紧扣两个核心模块的 $2\times 2$ 消融与码本利用率直证。<br>**放附录**：基准和基线细节（Appx A）。 | 结尾显式写 `Limitations` 段，首先坦承依赖预定义码本大小等约束（尾页截断），并如实披露真机 3 步抽屉任务总成功率 3/10 的长程衰减规律。 |
| 8 | **LDP** (`vhACnRfuYh`)<br>ICML 2025 **Spotlight**<br>Stanford / UC Berkeley | **模仿学习高度依赖昂贵专家数据，无法用无动作或次优数据**。解耦为“VAE 紧凑隐空间 + 隐空间扩散规划器（吃无动作数据）+ 扩散 IDM（吃次优失败轨迹）”，实现闭环高频重规划。<br>**算力**：轻量 β-VAE + 1D CNN Diffusion + MLPResNet IDM，**单卡级**。 | **仿真 + 真机**<br>低演示设定下 4 仿真任务（Robomimic Lift/Can/Square + ALOHA Cube，2 seeds × 50 ep）+ **真机 Franka Lift**（3×3 网格 45 trials × 3 seeds）。 | **3 图 / 4 表**。<br>**Fig 1**：左右双拼——左图说明异构数据解耦流向，右图对比传统动作模仿与隐空间稠密状态预测。 | 清晰 3 问：① 能否吃 **action-free** 数据（对比 DP-VPT 伪标与像素视频规划 UniPi-OL/CL，Tab 1）→ ② 能否吃 **suboptimal** 失败轨迹（对比 RC-DP / DP+Repr / DP PT+FT，Tab 2）→ ③ 真机低成本异构数据收益（Tab 3）+ 解码隐计划可视化（Fig 3）+ 稠密 vs 跳步分层消融（Tab 4）。 | **正文核心**：只做最紧扣主张的“稠密 vs 4 步跳步分层”1 个核心消融（Tab 4），绝不堆砌无关超参消融。<br>**明确设定**：主动声明“单任务低数据设定”，不夸大到通用多任务。 | 清晰界定在单任务模仿、低演示数据区，且利用失败轨迹/去动作遥操即可提升；坦承仅加单一数据源提升有限，两者协同才暴涨（0.65→0.95）。 |
| 9 | **HDFlow** (`3ZFvXHJwmB`)<br>ICML 2026 **Spotlight**<br>北大 / 银河通用 / 多伦多大学 | **长程稀疏奖励规划中，全扩散分层太慢、全流模型探索弱、高维 EBM 引导偏离流形**。提出“高维对比世界模型 + 流形投影 EBM 扩散高层规划 + Rectified Flow 极速低层轨迹”。<br>**算力**：冻结 DINOv2+RSSM + 轻量分层扩散/流，**单卡/多卡小规模**。 | **仿真 + 真机**<br>① FurnitureBench 4 组装任务（Low/Med/High 随机化，100 ep）；② RLBench 18 任务（249 变体）；③ OGBench 14 迷宫/拼图/操作任务（8 seeds）；④ **真机 FR3** 3 组装任务（微调 50 demos，10 ep）。 | **3 图 / 7 表**。<br>**Fig 1**：两阶段清爽流程图（对比世界模型学习 + 高层 EBM 扩散子目标 → 低层 Rectified Flow ODE 密轨迹）。<br>**Fig 2**：流形投影几何直观图。 | 严格 4 问：① 复杂长程主榜（FurnitureBench 三档随机化，Tab 1）→ ② **核心主张直击**：单/双范式网格（FD/HF/HD vs HDFlow）+ **推理耗时 ms**（Tab 2）→ ③ 逐项模块消融（去投影/去 EBM/去对比 WM，Tab 3）+ 子目标数 $K$ 消融（Tab 7）→ ④ 真机验证（Tab 4）+ 跨两大基准泛化（RLBench 18 + OGBench 14，Tab 5–6）。 | **正文核心**：Tab 2 仅用 `lamp` 1 任务、Tab 3 仅用 2 任务（Low 随机化）干净完成消融，不把所有 36 个任务全跑消融！<br>**放附录**：证明（Appx A.1）、数据集与基线细节（Appx B–D）、更多消融（Appx E）。 | 给出 Prop 4.2 指出高维引导误差按 $\Omega(\sqrt{d}/\sqrt{1-\bar\alpha_t})$ 恶化作为流形投影动机；实测如实披露高随机化与极端任务（puzzle 4×6 仅 14%、cube-triple 17%）仍有明显上限（尾页截断）。 |
| 10 | **PACT** (`ePFvXPdvhM`)<br>ICML 2026 **Spotlight**<br>清华 / 鹏城实验室 | **预训练扩散策略缺乏物理安全约束，直接强约束会触发“不可逆 OOD 崩塌”**。提出免演示、免任务奖励的自进化后训练课程蒸馏，将隐式安全教师得分稠密蒸馏入策略。<br>**算力**：全参微调 DP/DP3，**LoRA 微调 RDT-1B / $\pi_{0.5}$**，每任务 1000 rollout，低中算力。 | **仿真 + 真机**<br>RoboTwin 7 双臂操作任务 × **4 种基座策略**（DP, DP3, RDT-1B, $\pi_{0.5}$）+ **真机 4 任务**（含 3mm 精度 GPU 插装、抓鸡蛋、敲钉子等）。 | **8 图 / 4 表**。<br>**Fig 1**：总览 + 仿真/真机“安全与成功双升”打破权衡 + 3mm GPU 装配视觉锚点。<br>**Fig 3**：直击“直接蒸馏导致 OOD 崩塌 vs 课程蒸馏平滑迁移”。 | ① 跨 4 类异构基座策略（2D/3D/1B/VLA）验证“双指标同升”（Tab 1）→ ② 同预算对比 **On-policy**（IL+RL：PLD/PPO/DIPO，Tab 2 & Fig 4 效率曲线）→ ③ 对比 **Off-policy**（iDQL/离线蒸馏等，Tab 3）→ ④ 真机定性失败纠错 + 定量进展（Fig 5, 8）→ ⑤ 关键超参敏感度仅跑 **5 iterations** 快速验证（$\lambda, t_c$, rollout 数/UTD，Fig 6–7, Tab 4）。 | **正文核心**：消融只跑早期 5 iter 看收敛趋势，极大省卡；把 3 个彻底崩塌到 0% 的 on-policy 基线（AWR/RFT/QSM）细节放 Appx E.5，正文一笔带过。<br>**放附录**：定理证明与 $t<t_c$ 截断理论（Appx A）、安全代价分类与 3D 感知管线（Appx B）、基线实现（Appx C）。 | 坦诚依赖训练期可微物理安全代价（仿真靠特权状态、真机靠现成 3D 感知管线），但测试部署完全零特权/零护栏；Thm 3.3 显式假设代价有界（尾页截断）。 |
| 11 | **PostBC** (`HJ5F3R9Tmd`)<br>ICML 2026 **Spotlight**<br>UC Berkeley / Stanford（Levine & Finn 组） | **标准 BC 预训练在低数据密度区过度自信，导致下游 RL 微调缺乏“演示动作覆盖率”而失败**。理论证明 BC 后验混合（PostBC）达到极小极大近最优覆盖且不损预训练精度；实践仅需“扰动集成估方差 + 训练加状态自适应噪声”。<br>**算力**：监督集成 + 标准扩散策略微调，**单卡级**。 | **仿真 + 真机**<br>Robomimic 3 任务（5 seeds）+ LIBERO-90 Kitchen Scene 1–3 共 16 任务（3 seeds）× **3 种下游微调范式**（DSRL, DPPO, Best-of-N）+ **真机 WidowX** 1 任务（10 demos，Best-of-N）。 | **7 图 / 4 表**。<br>**Fig 1**：五格教学级机制对比图——演示数据 → BC 过拟合窄峰 → RL 无信号 vs PostBC 低密度区宽熵、高密度区保精准 → RL 高效提升。 | ① **严谨理论先定调**（Def 4.1 覆盖率 → Prop 2 证 BC 失败 → Prop 3 证均匀加噪 $\sigma$-BC 陷入根本权衡 → Thm 1 证 PostBC 近最优 → Thm 2 给极小极大下界）→ ② 高斯情形推导出可泛化采样（Prop 4 → 8 行 Alg 1）→ ③ 跨 3 类微调算法 × 2 仿真基准主结果（Fig 2–4, Tab 1）→ ④ **必检护栏**：验证预训练本身不掉点（Tab 2）→ ⑤ 机理拆解（Tab 4 交叉测 rollout 策略 vs test 策略，Fig 7 定性行为）+ 真机闭环（Tab 3）。 | **正文核心**：自创最强平凡对照 `σ-BC`（对应 Prop 3 的均匀噪声）直接对决理论预测；仅用一个 Lift 任务做 2×2 交叉归因（Tab 4）。<br>**放附录**：扩展相关工作（Sec A）、全部证明与正则细节（Sec B）、实现细节（Sec D）。 | 坦承理论在查表/马尔可夫演示者/高斯启发假设下建立，实战用集成方差近似；在 LIBERO Task 15 全员失败处诚实归因于预训练基线过差（尾页截断）。 |
| 12 | **ScaleMoE** (`oVS7o5jKJF`)<br>ICML 2026 **Spotlight**<br>山西大学 / 港中深 / 天大 / 港中大 | **单体 Actor-Critic（SimBa/BRC）宽度放大很快饱和**。将 Top-K 稀疏 MoE 同时引入 Actor 与 Critic，提出输出级/特征级两种门控融合。<br>**算力**：SimBa/BRC 8–64 小专家（20M 胜过 136M 单体 BRC-4096！），5e5–1M steps，**低中算力**。 | **纯仿真（0 真机）**<br>DMC Hard 7 任务（单任务 SimBa + 多任务 BRC）+ MetaWorld 50 任务 + HumanoidBench 20 任务（共 **77 任务**）；**8 seeds IQM + SE**。 | **12 图 / 0 表**。<br>**Fig 1**：输出级（Late）vs 特征级（Early）门控极简结构对比。<br>**Fig 2**：9 子图专家数 1→8 缩放曲线，直接画上等参单体基线黑/粉虚线一剑封喉。 | ① 专家数 Scaling（单任务 DMC 7 + 多任务 DMC/MetaWorld-50/HumanoidBench-20，Fig 2–4）→ ② 换简单 MLP 底座验证算法无关性（Fig 5）→ ③ **深层机理**：休眠神经元率 DNR（Fig 6）→ ④ **必答质疑两连击**：等参宽单体对比（Fig 7）+ 等规模普通 Ensemble 对比（证明 Ensemble 越放大越跌，Fig 8）→ ⑤ 专家激活热力图证任务特化（Fig 9）+ Top-K / MoE 类型 / 辅助损失权重消融（Fig 10–12）。 | **正文核心**：每张图只回答审稿人一个具体质疑（是不是只靠参数多？是不是等于 Ensemble？到底有没有特化？）。<br>**放附录**：详细算法伪代码（Appx A）、精确参数表（Appx F）、全训练曲线（Appx K）。 | 坦承高斯均值方差加权不是严格高斯混合（忽略协方差），并诚实说明专家数增加会带来额外训练耗时与显存，但在更小总参数下超越单体大网。 |
| 13 | **DAWN** (`tSMZHXtJwZ`)<br>ICML 2026 **Spotlight**<br>NTU / Mila / NUS（与 Sparse DRL 同组） | **残差 RL 样本效率低（需百万步），过往全在卷策略侧而忽略 Critic 价值学习**。剖析出两大特有瓶颈：**冷启动病理** + **结构尺度失配**，提出极简 **DAWN（20K 基策略数据锚定 + Critic LayerNorm）**，提速 **5×**。<br>**算力**：轻量残差 MLP + SAC，0.4M–1M steps，**单卡级**。 | **纯仿真（0 真机）**<br>ManiSkill 3 任务（用于深度机理剖析）+ ManiSkill & Adroit 共 **8 任务**（含 2 视觉任务）× **2 种基策略**（Diffusion Policy + BeT）；**8 seeds + 95% CI**。 | **14 图 / 0 表**。<br>**Fig 1**：**5× 提速总览双曲线**（ManiSkill & Adroit 聚合成功率 vs 训练进度，直接碾压 Vanilla Residual RL 与 Policy Decorator）。 | 教科书级 **RQ1→RQ2→RQ3** 推进：① 瓶颈 I（冷启动）：测 Warmup 数据量曲线 → **Q Grounding Error** 证价值锚定 → 证 **Explicit Critic Warmup 反而崩溃**（揭示冻结策略下 $|\alpha\log\pi|\gg|r|$ 熵主导机制 + Hard→Soft 切换失配，Fig 2–5）→ ② 瓶颈 II（尺度失配）：LN/HN 恢复敏感度 → 测 $\|\nabla_{a_{\text{res}}}Q\|$ 与 $|Q_{\text{full}}-Q_{\text{base}}|$ → $\lambda$ 鲁棒性选 LN → 证 **分布 Critic（C51/QR/TQC）无增益**（PC1 动作微移却映射为清晰 Q 均值漂移，Fig 6–10）→ ③ 汇总成极简 DAWN，跨 8 任务+视觉+BeT 主榜 & 消融（Fig 11–14）。 | **正文核心**：所有实验只在 3 个 ManiSkill 任务做透彻诊断，决不铺摊子；**反直觉负结果（显式预热失败、分布 Critic 无效、Actor 归一化无效）全变正文核心洞见！**<br>**放附录**：探索式 warmup 对照（Appx C.1.1）、初始化数学推导（Appx C.2）。 | 明确将残差幅度 $\lambda$ 归为唯一沿用前人设定的任务超参；诚实指出 HN 在小 $\lambda=0.05$ 退化所以选 LN（尾页截断）。 |
| 14 | **PAVE** (`UpA00uD6Ek`)<br>ICML 2026 **Spotlight**<br>韩国庆熙大学 | **连续 Actor-Critic 策略高频抖动，传统全改 Actor 是“治标且与回报冲突”**。用隐函数定理证明策略 Lipschitz 界 $L \le M/\mu$（混合偏导/动作曲率），提出纯 Critic 侧三项几何正则（MPR + VFC + Curv），**不改 Actor 任何代码**。<br>**算力**：SB3 轻量 MLP（TD3/SAC），标准 MuJoCo，**单卡极低算力**。 | **纯仿真（0 真机）**<br>Gymnasium / MuJoCo 6 环境（LunarLander, Pendulum, Reacher, Ant, Hopper, Walker2d）× **2 算法**（TD3 + SAC）；**5 seeds**。 | **1 图 / 8 表**。<br>**Fig 1**：**3D 混合偏导 Hessian 谱范数曲面图**（Base/CAPS/GRAD/ASAP 全是锯齿尖峰，唯独 PAVE 彻底“铺平”价值梯度场——视觉说服力炸裂！）。 | ① 理论建立：$J_\pi = -(\nabla^2_{aa}Q)^{-1}\nabla^2_{sa}Q \Rightarrow L\le M/\mu$（Sec 4）→ ② 有限差分/Hutchinson 迹近似落地（Sec 5）→ ③ TD3 & SAC 双算法主表（Return + FFT Smoothness，Tab 1–2）→ ④ 3D Hessian 曲面直观定性（Fig 1）→ ⑤ 观测噪声鲁棒性（Tab 3）→ ⑥ **理论闭环校验**：代理 vs 精确 Autograd Hessian 比值、$M_{\sup}$ 与严格凹率提升、时序梯度余弦/翻转率（Tab 4–6）→ ⑦ 增量消融 & 训练吞吐 FPS（Tab 7–8）。 | **正文核心**：极罕见但极高分的**“代理公式精确度检验表”（Tab 4–5）**，直接用 autograd 核验有限差分代理是否真压低了理论里的 $M$ 和拉高了 $\mu$。<br>**放附录**：全部 6 环境的 3D 曲面和完整每方法明细表。 | **教科书级坦诚控界**：Remark 4.2 承认边界饱和时不适用；Remark 4.4 承认无约束 Critic 仅 14–47% 满足严格凹，理论界只是正则动机，PAVE 将其升至 64–100%；诚实报告 SAC 在 2D Reacher 上略逊政策侧基线。 |
| 15 | **MSP** (`zqjKnzyRo4`)<br>ICML 2026 **Spotlight**<br>东北大学（中国） | **长程模仿学习中，离散多尺度有量化误差、连续自回归缺跨尺度概率一致、扩散多步推理太慢**。在连续 VAE 隐空间做时序下采样多尺度，用尺度自回归 Transformer 引导 1-NFE **MeanFlow** 生成。<br>**算力**：轻量 3 层 MLP-ResNet MeanFlow + DiT（参数仅 DSP 的 60%），**单卡级**。 | **仿真 + 真机**<br>① RoboTwin2.0 8 任务按 **4 档视距分组**（Short 100–150 / Med / Long / Extra-Long 450–650，2D+3D）；② LIBERO 5 suites + LIBERO-90 多任务 + 5-shot 迁移；③ **真机 Doosan 臂** 5 档视距任务（各 50 demos）。 | **8 图 / 4 表**。<br>**Fig 1**：人类认知“意图→粗规划→细执行”对应连续多尺度 1-NFE MeanFlow 概览。<br>**Fig 2**：两阶段清晰框图（因果 VAE + 多尺度 DiT/MeanFlow）。 | 严格 4 问：① 长程视距阶梯（RoboTwin2.0 2D/3D 四档视距 + LIBERO 4 suites，Tab 1–2）→ ② 多任务（LIBERO-90）与 5-shot 少样本迁移（Fig 4）→ ③ 核心组件消融（VAE/Scale/Diff/FM/MeanFlow，Tab 3）+ 尺度配置表（$T, F$, Scales，Tab 4）→ ④ **效率 Pareto 散点图**（SR vs Params & Inf. Time ms，Fig 5）+ 数据/训练效率（Fig 6）→ ⑤ 真机 5 档视距递进验证（Fig 7–8）。 | **正文核心**：消融全部集中在最能拉差距的 `LIBERO-Long` 一个套件，效率图只在 `move can pot` 单任务测，干净不啰嗦。<br>**放附录**：跨尺度概率一致性推导（Appx A）、任务细节与实现（Appx B–C）。 | 坦承在 LIBERO-Goal 上略逊于 $\pi_0$；主动在文首声明无利益冲突并清楚对比 CARP（离散码本）与 DSP（无概率一致）差异（尾页截断）。 |

---

## 2. 挑选 Idea 的五大共性规律（低算力团队如何避开大厂算力内卷）

从这 15 篇全部拿下 ICML Oral/Spotlight 的低/中算力论文中，可以清晰提炼出避开“拼万卡、拼十亿级 VLA 数据”的 **5 条黄金选题公式**：

1. **“治本翻转”切口：大家都在卷下游/表面模块，你翻出上游/隐性模块的真正病根**
   - **PAVE**：全领域（CAPS / L2C2 / LipsNet++）都在改 Actor 追求动作平滑 → 反手证明根因在 **Critic 价值梯度场几何**，不改 Actor 一行代码，直接凭隐函数定理拿下 Spotlight。
   - **DAWN**：残差 RL 全在卷策略设计（bounded residual / progressive exploration / latent steering）→ 指出瓶颈根本在 **Critic 价值学习**（冷启动病理 + 尺度失配），极简两步提速 5×。
   - **PostBC**：全领域都在卷 RL 微调算法（DPPO / DSRL / Best-of-N）→ 翻转视角追问 **“BC 预训练本身为什么会卡死下游 RL 微调”**，精准命中“演示动作覆盖率”缺口。
   - **MICE**：大家只知道标准 RL 有奖励 Q 值高估 → 翻转到安全 RL 发现 **Cost Critic 存在系统性低估**，一针见血解释为何 CRL 训练期反复违约，直接拿 **Oral**。

2. **“10 行代码撬动大结论”切口：用最朴素的算子，做最深度的机制解剖**
   - **Sparse DRL（Oral）**：核心算法就是初始化时**一次性随机删掉 90% 权重**（静态 Erdős-Rényi 掩码），不搞动态稀疏、不改 SAC/DDPG、不加 Reset，靠“为什么这 10 行代码能打破 SimBa 17M 缩放墙”的 4 维神经病理解剖拿 Oral。
   - **SimbaV2（Spotlight）**：没有发明新 RL 算法，只是把 LayerNorm + Weight Decay + MSE 统一换成“超球面投影 + 分布 Critic + 奖励缩放”，用 5M 小网络横扫 57 个任务。
   - **DAWN（Spotlight）**：最终方法只有两行配置——“先拿基策略跑 20K 数据进 Buffer + 给 Critic 加 LayerNorm”，但背后剖析得无比透彻。
   - **启示**：**方法简单绝不是劣势，反而是顶级优势**——前提是你的核心贡献不是“我试了个 trick 涨点了”，而是“我发现了隐藏的结构性瓶颈，并证明了极简原则性解法为何足以根治”。

3. **“解耦拆箱”切口：打破行业默认的“单一端到端范式”，拆出正交红利**
   - **HDFlow**：打破“分层规划上下层都用扩散模型”的惯性 → 高层需探索用 Diffusion（+流形 EBM），低层需速度和平滑用 Rectified Flow ODE。
   - **LDP**：打破“模仿学习端到端直出动作吃不了脏数据”的局限 → 在紧凑隐空间拆成“状态规划器（吃无动作数据）+ 逆动力学 IDM（吃次优失败数据）”。
   - **LipsNet++**：打破“用单一策略平滑约束硬扛观测噪声”的耦合 → 拆成经典控制论对应的“FFT 频域滤波层 + 雅可比平滑控制层”。

4. **“数学结构嫁接”切口：把经典控制/RL 数学结构（Bellman、微分几何、后验采样、概率一致）严丝合缝嵌进现代生成模型**
   - **TD-Flow（Oral）**：把 Bellman 算子线性结构嵌入 Flow Matching 概率路径，从根本上消除长视距 bootstrapping 方差（20 步→100 步，MSE 降 4 个数量级）。
   - **Bundle-mCBF（Spotlight）**：把局部测量不确定性从“外加噪声”重构为微分几何“纤维丛连接”，自然导出测量自适应 CBF。
   - **PACT（Spotlight）**：借 LLM 后训练对齐思想，把物理安全写成 CMDP 逆 KL 投影，导出“免似然、免奖励”的隐式安全教师得分蒸馏。
   - **STAR / MSP（Spotlight）**：前者把旋转梯度流嵌进残差 VQ 根治码本塌缩；后者用 1-NFE MeanFlow 实现连续多尺度概率一致。

5. **“小载体先证明原理，大基模做 LoRA 锦上添花”的算力避卷法则**
   - 15 篇里 **0 篇从头训 3B+ 基模**。唯一碰到十亿级模型的 **PACT**，全部机理验证、基线对决与消融都在轻量的 **Diffusion Policy（DP）** 上完成，最后只在主表 Tab 1 用 **LoRA** 把方法外推到 `RDT-1B` 和 `π0.5` 上证明通用性。
   - 其余 14 篇的核心网络规模几乎都在 **0.1M–20M 参数**、单卡 3090/4090/A100 即可跑完。

---

## 3. 设计与推进实验的“宏观论文导向”原则（直击“防钻牛角尖”）

许多自动化科研代理或研究生最容易犯的病，是陷入**“局部指标微调狂热”**（死磕某个任务多涨 1%、反复换超参跑几十轮边角消融），却忘记实验的唯一目的是**回答 2–4 个顶层论文 Claim**。从 15 篇高分论文中，可以抽出四条极其硬核的执行原则：

### 原则 1：强制“3–4 个顶层 RQ 锁死实验蓝图”（先定图表槽位，再派实验）
几乎所有高分论文的实验章节都严格按 **“总—因—拆—广”4 段式推进**，每段只服务 1 个核心问题，绝不多跑无归属的实验：
- **第 1 段（总：主战场一剑封喉）**：证明在最对口的主基准/阶梯上，方法相对最强对口基线有清晰、不可归因于噪声的胜出（如 SimbaV2 的 57 任务主表、HDFlow 的 FurnitureBench 三档随机化、MSP 的 RoboTwin2.0 四档视距）。
- **第 2 段（因：机理直接探针，最能防钻牛角尖！）**：**不看任务总分，而是直接测量你所宣称的中间机理变量！**
  - 宣称“缓解可塑性退化” → 测 `Srank`、`Dormant Ratio`、`Gradient Norm`、`Reset 诊断`（Sparse DRL, ScaleMoE）；
  - 宣称“稳住优化范数” → 测特征/权重/梯度范数 + `Encoder vs Predictor ELR`（SimbaV2）；
  - 宣称“解决冷启动与尺度失配” → 测 `Q Grounding Error`、`|\alpha\log\pi| vs |r|`、`\|\nabla_{a_{\text{res}}}Q\|`（DAWN）；
  - 宣称“铺平 Q 梯度场并保持凹度” → 用精确 autograd 实测 `M_sup`、严格凹率（14–47% → 64–100%）、相邻步梯度余弦与翻转率（PAVE）；
  - 宣称“修复代价低估” → 测 `Estimated Cost - True MC Cost` 曲线趋零（MICE）；
  - 宣称“根治码本塌缩/自动滤波” → 画 16-code 利用率分布（STAR）、画滤波矩阵 $H$ 与无噪信号频谱热图对比（LipsNet++）。
- **第 3 段（拆：精准消融 + 反直觉对照）**：只消融核心机制的 2–4 个支柱，且**主动构造最致命的“平凡对照（Trivial Baseline）”**把审稿人的嘴提前堵死：
  - PostBC 构造 `σ-BC`（均匀加噪）证“状态自适应后验方差”不可替代；
  - MICE 构造“加固定常数 3/5/15”证“闪光灯记忆伪计数”不可替代；
  - ScaleMoE 构造“等参宽单体 BRC”和“等规模 Ensemble”证“稀疏门控路由”不可替代；
  - Sparse DRL 构造 `SparseInit`（仅零初始化不固定掩码）证“静态拓扑稀疏”不可替代。
- **第 4 段（广：正交泛化轴）**：挑 1–2 个正交轴证明不是过拟合到单一设定（换基座算法 TD3/SAC、DP/BeT、SimBa/BRC；换模态 2D/3D、状态/视觉；换真机或跨基准）。

### 原则 2：“可控诊断载体 + 主流公开 3D/高维基准”双层配比，切忌在昂贵大基准上做地毯式消融
观察高分论文如何省算力又极具说服力：
- **用小而可控的子集/简单载体做机理剖析和全套消融**：
  - **LipsNet++**：用 2 维 `Double Integrator`（秒级训练、有解析结构）把频谱、包络、噪声曲线、雷达图、消融全打穿，再到 DMC 4 任务 + 实车验证。
  - **TD-Flow**：用 `Pointmass Loop` 跑 5 档视距（5→100 步）验证 $\gamma^2$ 方差定理，大基准 19 任务只跑关键的 $\gamma=0.99$（视距 100）。
  - **SimbaV2**：主榜覆盖 57 个任务，但所有动力学追踪、宽/深/UTD 缩放只在提炼出的 **2 个高难子集（DMC-Hard 7 + HBench-Hard 5）** 上跑，绝不拿 57 任务全扫缩放。
  - **DAWN**：所有 10 张机理诊断图全在 **3 个 ManiSkill 任务**上完成，最后才把定型的极简 DAWN 扩展到 ManiSkill+Adroit 8 任务 + BeT。
  - **HDFlow / MSP / PACT**：消融只选 **1–2 个最难代表任务**（`lamp` / `one_leg` / `LIBERO-Long`），PACT 的超参敏感度甚至明确只跑 **前 5 iterations** 看早期收敛趋势就收工！
- **实操铁律（治好模型钻牛角尖）**：在推进阶段，若在诊断子集上核心机理变量（如 Grounding Error、Dormant Ratio、Hessian 凹率）已经清晰分化且主指标显著跃升，**立刻冻结设计进入正交泛化和主榜，严禁在单任务上无限精调超参！**

### 原则 3：果断“砍掉/放附录” vs “绝对不能省”的硬核边界清单

| 类别 | 具体内容 | 一手论文例证 |
|---|---|---|
| **果断不进正文 / 放附录 / 探索期不做** | 1. 琐碎超参网格敏感度（权重系数、窗口长度、隐藏层细节）<br>2. 每个单独任务的完整学习曲线与大长表<br>3. 已经明显崩塌的次要基线细节<br>4. 不改变核心判断的辅助模块微调（如只换激活函数、只换优化器细节）<br>5. 无机理关联的“盲目堆第 4/5 套无关基准” | • LipsNet++ 把 $\lambda_k/\lambda_h/N$ 敏感度和耗时全丢 Appx E–H；<br>• PACT 把崩塌到 0% 的 AWR/RFT/QSM 放 Appx E.5；<br>• SimbaV2 把完整单任务曲线和“Simba+Dist”反证放 Appx G–H；<br>• ScaleMoE 把精确参数表和全训练曲线放 Appx F, K。 |
| **绝对不能省（缺少必被 ICML 拒稿）** | 1. **机理直接探针图/表**（连接“方法”与“涨点”的因果桥梁）<br>2. **阶梯/缩放压力曲线**（视距、噪声、随机化、宽/深/UTD/专家数）<br>3. **严格公平预算/等参对照**（同 UTD、同参数、同激活函数、同 rollout 预算）<br>4. **第二正交评价轴 / Pareto 前沿**（性能 vs 平滑 / 安全 / 延迟 / 参数量）<br>5. **跨底座/跨范式正交验证**（至少 2 种基算法或 2 套互补基准） | • PAVE 全部基线统一换成 `SiLU` 保证公平，且用 autograd 核验代理误差；<br>• ScaleMoE 必做等参宽 BRC + Ensemble 对照；<br>• HDFlow/MSP 必报推理耗时（ms）与参数量 Pareto；<br>• PACT/MICE/Bundle-mCBF 必同表报“任务成功 + 安全/违约率”。 |

### 原则 4：把“反直觉负结果”转化为论文最锐利的护城河
- **DAWN** 发现“显式预热 Critic 反而崩塌”和“分布式 Critic（C51/QR/TQC）毫无增益”，**没有藏着掖着或硬调到涨点**，而是深挖出“冻结策略下 $|\alpha\log\pi|\gg|r|$ 熵主导崩塌”与“动作微移映射为 Q 均值漂移”两条硬核科学发现，直接成为全篇最让审稿人拍案叫绝的章节（Sec 3.1.2 & 3.2.2）。
- **Sparse DRL & SimbaV2** 故意给自己的方法加上业内神技 `Periodic Reset`，展示“稠密网络靠 Reset 续命，而我们的稀疏/超球面网络加 Reset 反而轻微掉点”——**用一个负结果反向铁证“可塑性病理已被原生根除”！**

---

## 4. 行文包装技巧：如何把“极简改动”讲成 Oral / Spotlight 故事

1. **概念升维命名法（拒绝“工程补丁味”，命名直指机理）**
   - 坏命名：“Add 20K base rollout to buffer + Critic LayerNorm”
   - 高分命名（DAWN）：**Cold Start Pathology → Data-Anchored Warmup (Value Anchor)** + **Structural Scale Mismatch → Representation Sensitivity Restoration**。
   - 坏命名：“Add KNN penalty on previous bad states”
   - 高分命名（MICE）：**Flashbulb Memory（闪光灯记忆）** + **Controlling Underestimation Bias**。
   - 坏命名：“Add gradient smoothing penalty to Q-network”
   - 高分命名（PAVE）：**Policy-Aware Value-field Equalization（价值场均衡）** + **Treating the Cause rather than the Symptom**。
   - 坏命名：“Gradually increase constraint weight during distillation”
   - 高分命名（PACT）：**Curriculum Distillation to Mitigate Irreversible OOD Collapse** + **Implicit Safety Teacher**。

2. **“治标 vs 治本”黄金三段式 Introduction 叙事**
   - **第一击**：承认主流范式有效，但暴露一个所有人习以为常却致命的失效场景（SimBa 超 17M 崩塌、RL 动作高频抖动、CRL 训练期持续违约、扩散策略后训练安全崩塌、残差 RL 要百万步）。
   - **第二击**：一针见血指出前人全是“治标”或“相互冲突”（Reset 粗暴打断优化、改 Actor 与最大化 Q 冲突、直接约束把策略推入 OOD、全层用扩散拖慢实时性），抛出一个直击核心的**单句中心提问**（如 Sparse DRL 居中斜体问句、HDFlow 问“单一生成范式是否适合所有层级？”、DAWN 列出 RQ1–RQ3）。
   - **第三击**：先给**机制/理论洞见**，再顺理成章“长出”极简解法——让审稿人觉得“原来这么简单的改动背后有如此深刻的几何/优化必然性，我怎么没想到！”。

3. **Figure 1 的四种顶级定调模板（决定审稿人前 30 秒好感度）**
   - **模板 1：反常识缩放/效率暴击图**（Sparse DRL、SimbaV2、DAWN）：不用画复杂框架图，直接用一张对比强烈的红蓝曲线图展示“旧 SOTA 撞墙/慢 5 倍 vs 我们一路狂飙”。最适合**极简方法 + 强实证发现**类论文。
   - **模板 2：左病理 / 右解药的双栏机制直觉图**（STAR、PostBC、MICE、PACT）：用极简几何/分布示意图把抽象数学（STE 梯度塌缩 vs 旋转梯度、BC 窄峰过拟合 vs PostBC 宽后验、直接蒸馏 OOD 崩塌 vs 课程迁移）变成一眼秒懂的视觉隐喻。
   - **模板 3：两阶段极简数据流图**（HDFlow、LDP、MSP、ScaleMoE）：强调“模块解耦、各司其职”，把异构输入或高低层分工画得极其清爽。
   - **模板 4：物理/数学场视觉震慑图**（PAVE 的 3D 混合偏导 Hessian 曲面、Bundle-mCBF 的三物理场景轨迹）：直接把看不见的“Q 梯度场锯齿尖峰 vs 铺平后的光滑曲面”可视化，胜过千言万语。

4. **“前置 Remark 拆弹 + 精准控界”赢得高级审稿人信任**
   - 最高段位的包装**不是吹嘘完美无缺**，而是像 **PAVE（Remark 4.2 & 4.4）** 那样，在证明完定理后主动坦承假设在神经网络上并非 100% 满足（无约束 Critic 仅 14–47% 满足严格凹），把理论精确定位为“原则性正则化动机”，随即用实测证明方法将其提升至 64–100%。
   - 如 **SimbaV2（Tab 1）** 主动标注近似 CI 的脚注、**PostBC** 坦承 LIBERO Task 15 全员失败源于预训练基线过弱、**MSP** 坦承 LIBERO-Goal 略低于 $\pi_0$——这种克制而透明的科学口吻，让 ICML AC 几乎找不到“overclaiming”的扣分点。

---

# 板块 B：【独立分出】ICML 特有的评审偏好与口味

> 相比 RSS / CoRL / ICRA（纯机器人硬件与系统导向）和 ICLR（表征学习与大开大合概念导向），基于这 15 篇 ICML 2025/2026 Oral & Spotlight 的一手统计，ICML 在机器人/具身/控制领域呈现出**高度鲜明且可量化的评审口味**：

## 1. 真机实验在 ICML 的真实地位：不是入场券，3/3 Oral 全是纯仿真！

| 统计维度 | 数量 / 占比（总计 15 篇） | 具体论文名单 |
|---|---|---|
| **纯仿真（0 真机）** | **8 / 15（53.3%）** | **全部 3 篇 Oral**：TD-Flow, Sparse DRL, MICE；<br>**5 篇 Spotlight**：SimbaV2, Bundle-mCBF, DAWN, PAVE, ScaleMoE |
| **仿真 + 真机** | **7 / 15（46.7%）** | **4 篇 `applications->robotics`**：LDP, HDFlow, PACT, MSP；<br>**3 篇 RL/DL 跨界**：LipsNet++, STAR, PostBC |

- **核心规律**：
  1. **在 ICML，纯仿真完全能拿 Oral 和高分 Spotlight（甚至 Oral 全是纯仿真！）**。只要你的问题切口属于**通用机器学习/RL/优化/生成/安全控制原理**（如缩放律、TD 流动方差、CRL 低估偏差、Critic 几何、残差价值学习、MoE 路由、纤维丛安全动力学），ICML 审稿人根本不会因为“没有真机”而拒稿，反而更看重仿真中的**大任务覆盖、多随机种子统计严谨度与深度机理证明**。
  2. **真机只在 `applications->robotics` 赛道或强调“物理部署/传感噪声”主张时是强加分项**（如 PACT 毫米级 GPU 插装、LipsNet++ 实体小车高频噪声、HDFlow/MSP/STAR/LDP/PostBC 操作任务）。即便如此，这 7 篇也**无一例外地先在公开仿真基准上打赢全套严谨对照与消融**，真机只占 0.5–1 页（1–5 个任务、10–45 trials），用来闭环证实“仿真规律能落地”，绝不靠硬件改装和工程演示糊弄过审。

## 2. ICML 独有的“双引擎硬通货”：精悍预测性理论 vs 物理级机理诊断仪

将 15 篇按论证引擎分类，呈现出惊人的 **“二元硬通货”格局（无一例外，非此即彼，或双修）**：

1. **引擎一：有明确预测力的精悍数学理论（8 / 15 篇，53.3%）**
   - 名单：TD-Flow（1-Wasserstein 收缩 + 精确梯度方差差值含 $\gamma^2$）、MICE（TV 散度界 + 最坏违约界 + 概率 1 收敛）、Bundle-mCBF（纤维丛安全概率界 $1-\exp(-c/\delta_v^2)$ + 指数收敛）、PostBC（上界 + 极小极大下界证明几乎不可改进）、PACT（隐式教师最优性 + 课程单调安全改进 + KL 策略漂移上界）、PAVE（隐函数定理导出的 $L\le M/\mu$ 谱界）、LipsNet++（局部 Lipschitz 雅可比逼近定理）、HDFlow（高维引导误差 $\Omega(\sqrt{d}/\sqrt{1-\bar\alpha_t})$ 下界）。
   - **ICML 口味细节**：ICML 审稿人极讨厌“为了凑定理而贴无关的泛函分析装饰”。上述 8 篇的理论有一个共同特征——**定理直接预言了实验图表的形状，或直接推导出算法里的每一项损失函数**（例如 TD-Flow 的 $\gamma^2$ 预言了 Fig.2 长视距分化；PAVE 的 $M/\mu$ 直接解释了为什么缺了 Curvature 项会“过平滑崩塌”；PostBC 的下界直接否决了均匀噪声 $\sigma$-BC）。

2. **引擎二：0 定理但具备“物理学家式受控解剖 + Scaling Law”的硬核实证科学（7 / 15 篇，46.7%）**
   - 名单：Sparse DRL（Oral）、SimbaV2、DAWN、ScaleMoE、STAR、LDP、MSP。
   - **ICML 口味细节**：没有定理照样能拿 ICML Oral（Sparse DRL）和高分 Spotlight（SimbaV2, DAWN, ScaleMoE），但必须满足**两大严苛标准之一**：
     - **标准 A（深度优化/表征法医解剖）**：引入一套可量化、可复现的底层诊断指标（Srank、Dormant Ratio、Parameter/Feature/Gradient Norm、ELR、Q Grounding Error、Residual Sensitivity、Gradient Covariance、Codebook Usage），把“为什么有效、为什么旧法失败”拆解到梯度与表征层面；
     - **标准 B（清晰 Scaling Law 或跨范式效率突破）**：给出 Width / Depth / UTD / Experts（1→64）/ Horizon（Short→Extra-Long）的单调缩放曲线与参数-推理时间 Pareto 优势。

## 3. “算法一般性（Algorithm-Agnostic / Drop-in）”压倒“机器人专属工程”

ICML 审稿人群体以核心 ML/RL/理论学者为主，最在意**“我明天能不能把你的思想用到别的算法和问题上？”**。这 15 篇几乎全部做了**正交跨底座验证**：
- **跨 RL 算法**：Sparse DRL（SAC + DDPG）、PAVE（TD3 + SAC）、LipsNet++（INFADP + TD3 + DSAC）、MICE（CPO + PIDLag）、ScaleMoE（SimBa + BRC + MLP）；
- **跨生成/策略基座**：PACT（DP + DP3 + RDT-1B + $\pi_{0.5}$）、PostBC（DSRL + DPPO + Best-of-N）、DAWN（DP + BeT）；
- **跨学习范式/模态**：Sparse DRL（状态 + Visual + Streaming）、SimbaV2（Online + Offline D4RL）、MSP（2D 图像 + 3D 点云 + 多任务 + 5-shot）、TD-Flow（Flow Matching + Diffusion 统一推广）。
- **结论**：哪怕研究起源于机器人操作，在 ICML 也必须**剥离掉具体机械臂/传感器的绑定，把问题抽象为通用的连续控制、后训练对齐、生成规划、价值学习或网络缩放问题**，并至少在 2 种不同底座算法或 2 套不同基准族上验证其通用性。

## 4. 统计严谨度与基准广度的 ICML 高标尺

相比部分机器人会议接受“3 个自建任务 × 10 次真机试验”，ICML 对**统计可信度与公平性细节**有近乎洁癖的要求：
- **多随机种子 + 置信区间/IQM 成为标配**：DAWN（8 seeds + 95% CI）、ScaleMoE（8 seeds IQM + SE）、HDFlow OGBench（8 seeds）、MICE（6 seeds）、PAVE（5 seeds）、Sparse DRL（5 seeds）、SimbaV2（Welch's t-test 0.05 显著性高亮 + 95% CI）。
- **多基准、多难度阶梯覆盖**：SimbaV2 测 57 个连续控制任务（横跨 4 大套件）、ScaleMoE 测 77 任务（3 大套件）、STAR 测 180 任务（LIBERO + MetaWorld）、HDFlow 测 36 任务（FurnitureBench + RLBench + OGBench）、TD-Flow 测 22 任务（4 域）。
- **极致的变量公平控制**：PAVE 为了给 `LCurv` 算二阶导把激活函数换成了 $C^2$ 的 SiLU，为了不占便宜，**把所有对比基线（TD3/SAC/CAPS/GRAD/ASAP）全部重跑成 `SiLU-unified` 版本**；SimbaV2 坚持“全 57 个任务一套固定超参不逐任务调参”；ScaleMoE 专门卡死“与单体基线完全同 UTD、同参数量”；PACT 所有 on/off-policy 基线全部从同一个预训练 DP 出发、卡死同环境交互与更新预算。

## 5. ICML vs RSS/CoRL vs ICLR 四维评审口味速查表

| 维度 | **ICML（本报告实证聚焦）** | **RSS / CoRL / ICRA** | **ICLR** |
|---|---|---|---|
| **第一价值锚** | **通用机器学习/优化/控制原理**（数学机理、收敛/方差/几何界、缩放律、深度优化诊断） | **真实物理世界机器人能力**（灵巧/长程/接触丰富任务成功率、硬件系统鲁棒性、Sim2Real） | **表征学习、新范式概念与大尺度涌现现象**（叙事张力、架构/表征创新、跨领域灵感） |
| **真机实验权重** | **非必需（53% 含全部 Oral 为纯仿真）**；仅在 `applications->robotics` 子赛道作闭环加分项 | **近乎硬门槛**（无真机极难拿高分/Oral，真机难度与视频说服力权重极大） | **加分项但非必需**；偏向看通用基准与概念验证 |
| **理论 / 机理要求** | **极高**（要么精悍预测性定理，要么物理级优化/梯度/表征诊断仪，二者必居其一） | **中低**（更重物理直觉、系统闭环与真实故障恢复分析） | **中高**（重视实证洞察与表征可视化，对严密收敛/下界定理要求略低于 ICML） |
| **方法复杂度容忍度** | **偏好极简+原则性（Minimal & Principled）**；痛恨无解释的拼积木 | 容忍度较高（允许为了真机跑通而集成感知、规划、底层控制等多模块系统） | 偏好简洁优雅的架构或损失函数创新 |
| **统计与基准广度** | **极高**（5–8 seeds、CI/IQM/t-test、跨多基准/跨底座算法、严格等参等预算） | 中等（真机常为 10–30 trials，仿真 1–2 套主流机器人基准） | 高（重视跨任务泛化与公开榜严谨对比） |

## 6. 哪 5 类具身/机器人工作最容易在 ICML 吃亏？（红线避坑清单）

1. **“多模块工程拼盘”而无统一数学或优化机理**：把 VLM + 点云编码 + 扩散策略 + 规则安全滤网拼在一起涨了 15%，但说不清核心的通用 ML 原理是什么 → ICML 审稿人常评 `engineering system, lacks principled insight, better suited for ICRA/RSS`。
2. **绑死单一硬件/特定传感器/手工奖励塑形的工作**：方法核心依赖某款特定夹爪几何、手写稠密奖励或特定标定管线，无法迁移到标准 RL/IL 底座 → 在 ICML 会被直接扣“缺乏一般性”。
3. **“只报总成功率，零机理诊断”的黑箱刷榜**：就算 LIBERO/RoboTwin 涨了 10%，但既无理论界、又不展示为何涨点的中间物理/表征/梯度证据（且没和最强的平凡基线如 $\sigma$-BC / 固定常数 / 等参宽网对照）→ 极易落入 borderline 甚至被拒。
4. **单基准、小样本、隐藏不公平细节**：只在 1 套简单环境跑 3 个任务 × 3 seeds，或者自己用了更好的网络容量/激活函数/额外数据却不跟基线对齐 → ICML 审稿人对控制变量极度敏感，一抓一个准。
5. **过度宣称（Overclaiming）与“伪大一统”叙事**：在有限仿真设定或有前提假设的理论下，口号喊得像“彻底解决通用具身控制/通用安全”，而不像 PAVE / PostBC / SimbaV2 那样用 Remark 和精准 Scope 坦诚边界 → 在 ICML 极易激发审稿人反感并触发严厉压分。

---

## 附：面向本团队（统一冲刺 ICML 2027）的一页落地 Checklist

1. **选题筛选（立项前）**：优先选择**“治本翻转 / 极简算子+深挖机理 / 异构解耦 / 数学结构嵌入”**四类切口；强制过一遍**“Algorithm-Agnostic 测试”**——如果去掉具体机器人名字，它是否仍然是一个漂亮的 ICML 机器学习/RL/生成/控制问题？
2. **理论或机理双引擎二选一（立项即定）**：要么提前规划 **1–2 条直接预言实验现象的精悍定理/界**（如方差分解、Lipschitz 界、策略漂移界、上下界匹配），要么提前规划 **3–4 个硬核底层诊断探针**（如梯度敏感度、有效秩、休眠率、Grounding Error、Hessian 凹率、频谱/利用率分布）。
3. **实验推进（防钻牛角尖）**：锁定 **3–4 个顶层 RQ**；所有机理诊断和消融只在 **2–3 个代表性高难任务（或 1 个可控诊断载体）** 上跑透，达标立刻冻结设计，转向 **跨 2 种底座算法 × 2 套主流公开基准（5–8 seeds + 95% CI/IQM）** + **1–2 个致命平凡对照** + **第二正交指标/Pareto 曲线**。
4. **真机定位**：冲刺 ICML **绝不因缺真机而放弃强算法/强理论/强缩放 Idea**（3/3 Oral 全纯仿真）；仅当课题明确走 `applications->robotics` 赛道时，在仿真全套闭环后再补 1–3 个高信噪比真机任务锦上添花。
5. **包装收口**：把极简改动升维命名成机理概念；Figure 1 用“暴击缩放曲线”或“左病理/右解药机制图”30 秒定调；所有反直觉负结果转化为机制洞见；用 Remark/Scope 坦诚边界，坚决杜绝 Overclaiming。
