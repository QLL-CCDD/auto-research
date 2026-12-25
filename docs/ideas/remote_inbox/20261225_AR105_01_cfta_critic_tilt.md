# 远程 Idea 调研与立项合同：`20261225_AR105_01_cfta_critic_tilt`

- **提交时间**：`2026-12-25 09:25 UTC`
- **战线与编号**：`AR105`（`bench_eval_diag`） · **`AR105-01`**
- **目标会议**：**严格锁定 `ICML 2027` Main Track（非 Position Track！）**
- **ICML 2026 真录用锚定（`search-peers --venue ICML --top 10`）**：`top-10 mean_sim = 0.209`（`track=main`，`position_anchors = 0/10`，无 G40/G42 告警）
- **参考核心锚点论文**（严格排除 `arXiv:2612.*` 同期工作）：
  1. `Evaluating OOD Actions in Offline RL via Quantile Advantage (ADAC)`（`ICLR 2027`, `OpenReview:DReSwYwieE`）
  2. `Model Selection for Off-Policy Evaluation via Bellman Tournaments (PBV)`（`arXiv:2610.35748`）& `LSTD-Tournament`（`NeurIPS 2025`）& `Supervised Bellman Validation (SBV)`（`arXiv:2302.00141`）
  3. `CriticHack: Evaluating Visual Rewards Under Robot Policy Optimization`（`arXiv:2610.02527`）
  4. `From Ranking to Selection: Evaluating Representation Proxies in RL`（`ICLR 2027`, avg=3.67, `OpenReview:hweb3jGXCJ`）
  5. `Inference-Time Reward Hacking in LLMs (HedgeTune)`（`arXiv:2506.19248`）、`Catastrophic Goodhart`（`arXiv:2407.14503`, `NeurIPS 2024`）& `ASPC`（`arXiv:2508.19900`, `ICLR 2026`）
- **已核查避坑墓碑与红线边界**（经 `g2` `ledger_cli.py lessons` 实测排查）：
  - 彻底避开 `BENCH-04`（具身 WM VLM 裁判 Position 线）、`CS-FAS`（WM 潜白化 + 分叉态首步）、`BENCH-01/03/05/06/07/08`、`NV40-01`、`NV102-01..07`、`NV7-01/03`（`SRP-FQE` 推前灵敏度 FQE 墓碑）、`NV301-01`；
  - 严格零触碰禁区：零 VLA/BC/SFT/action-chunk/flow·diffusion 动作头（全线仅用标准 MLP/Gaussian Critic 与 AWR Actor）、零 `3B+` 模型、零地图/导航/SLAM、零灵巧手/外设、零 RoboDojo/手搓 XML、零人工众包标注。

---

## 头号候选 `AR105-01`：`CFTA` — 超越 Bellman 误差：离线 RL Critic 选型与自适应提取的交叉折策略倾斜审计

- **题型与方向**：`低工作量评价诊断 + 算法级建设性修复`（`diagnostic_and_method`） | `Bench & Eval × Offline RL / OPE`
- **核心科学问题（1 句大白话）**：为什么在离线 RL 与 OPE 中，拥有极低行为分布 Bellman 误差（甚至通过无偏 `SBV/PBV` 校验）与高整体动作相关度 $\rho$ 的直接 Critic（`IQL/CQL/FQE`）及动力学+状态值评估器（`ADAC` 的 $\hat V(\hat T(s,a))$），在策略提取时仍会触发灾难性 OOD 价值高估崩盘；如何在**零仿真器查询、零人工标定悲观系数 $\lambda$** 下，离线精准筛出真实提取最强的 Critic 检查点并自动锁定逐状态最安全提取温度 $\beta^*(s)$？

### 一、G42 具名推翻/修正靶子（≥2 篇已发表论文/榜单结论）与反常识预验尸

1. **靶子 1 — `ADAC`（`OpenReview:DReSwYwieE`, ICLR 2027）**：主张通过“学动力学 $\hat T(s,a)$ + 离线状态值 $\hat V(\hat s')$”绕开直接 $Q(s,a)$ 的 OOD 动作高估（ICLR 2027 审稿人明确指出其缺少直接 OOD 动作评估验证）。本文通过**真实物理仿真器 Oracle 动作审计**证明：即便 $\hat T$ 单步预测 MSE 与 $\hat V$ Bellman 误差都很低，策略提取梯度 $\nabla_a \hat V(\hat T(s,a)) = J_{\hat T}^\top \nabla_{s'}\hat V$ 仍会将 $\hat T$ 微小误差精准对齐至 $\nabla_{s'}\hat V$ 最陡上升方向，在剥离 BC 掩盖后产生不亚于甚至劣于直接 $Q(s,a)$ 的 OOD 提取遗憾。
2. **靶子 2 — `SBV`（`arXiv:2302.00141`）与 `PBV`（`arXiv:2610.35748`）/ `LSTD-Tournament`（NeurIPS 2025）**：主张修正双采样偏差或用成对 Bellman 锦标赛最小化行为分布加权 Bellman 误差即可选出最优离线 Critic。本文借精确 Gibbs 倾斜协方差分解与**等 MSE 残差尾部置换反例**证明：即使整体 Bellman 误差无偏且极小，只要上尾正向误差与高估值正相关，在提取温度收紧时便会诱发系统性选型反转。
3. **靶子 3 — `DOPE / FQE` 离线选型惯例（`Fu et al., ICLR 2021`；`Paine et al., NeurIPS 2020`；`arXiv:2109.10813`）与 `CriticHack`（`arXiv:2610.02527`）**：推翻“低留出 TD 误差 / 高行为分布 Spearman $\rho$ $\Rightarrow$ 强提取策略”的隐含假设，并将 `CriticHack` 从 8B 视觉 VLM 奖励+手工重渲染推广为领域无关、零 VLM、零渲染的离线 RL Critic 通用审计协议。
- **反常识预验尸（`premortem_triviality`）**：本课题绝非“MSBE 有双采样偏差”或“训练/验证需切分”的 1+1=2 教科书常识——即使在**严格留出轨迹、零双采样偏差、且整体 Bellman MSE 与整体 Spearman $\rho > 0.90$ 完全相等**的两个 Critic 间，仅置换前 5% 残差尾部的正负对齐方向，即可把真实策略提取从近最优翻转为灾难性崩溃；而 `SBV/PBV/TD-MSE` 对此置换 100% 盲视，唯独轨迹切分交叉折倾斜审计（`CFTA`）能以零仿真器查询与零手调悲观系数 $\lambda$ 精准捕获经验 Goodhart 峰。

### 二、上游工作谱系与独立漏洞解剖（不盲信作者 Limitation）

- **承接的上游 3 条脉络**：
  1. **离线 RL Critic/OPE 选型线**：`Paine et al.` (NeurIPS 2020) / `DOPE` (ICLR 2021) $\to$ `SBV` (`2302.00141`) $\to$ `LSTD-Tournament` (NeurIPS 2025) $\to$ `PBV` (`2610.35748`)，全线都在行为分布 $\mu$ 上最小化整体 Bellman 误差或固定策略估值 MSE；
  2. **OOD 动作评估与奖励过优化线**：`Gao et al.` (`2210.10760`) / `Coste et al.` (`2310.02743`) / `Eisenstein et al.` (`2312.09244`) / `Catastrophic Goodhart` (`2407.14503`) / `HedgeTune` (`2506.19248`) 揭示了 KL 倾斜下的 Goodhart 峰（但局限于 LLM RLHF 固定代理或同数据集成）；`CriticHack` (`2610.02527`) 在视觉 VLM 奖励中复现了 bulk check 通过但优化放大的现象；`ADAC` (`DReSwYwieE`) 试图用 $\hat V(\hat T(s,a))$ 规避 OOD 动作评估；
  3. **自适应约束提取线**：`IQL / AWR / AWAC` 依赖极度敏感的全局固定温度 $\beta$；`ASPC` (`2508.19900`, ICLR 2026) 用二阶双层优化在线缩放全局约束权重；`SAC-N/EDAC` 与 `Coste et al.` 依赖无法离线标定的固定悲观系数 $\lambda$。
- **从实验与隐含假设中独立揪出的真裂缝**：
  1. **行为分布均值误差 vs 策略提取倾斜误差的数学脱钩**：设误差 $e(s,a) = \hat Q(s,a) - Q^{\pi_b}(s,a)$，对任意 Boltzmann / AWR 提取策略 $\pi_{\hat Q, \beta}(a|s) \propto \pi_b(a|s)\exp(\hat Q(s,a)/\beta)$，利用指数族/Gibbs 累积量恒等式（诚实定位为操作性分解，不吹嘘基础微积分公式为新定理）可得精确提取高估分解：
     $$\mathbb{E}_{\pi_{\hat Q,\beta}}[\hat Q - Q^{\pi_b}] = \mathbb{E}_{\pi_b}[e] + \int_0^{1/\beta} \mathrm{Cov}_{\pi_{\hat Q, 1/t}}\big(e(s,a),\,\hat Q(s,a)\big)\,dt.$$
     提取崩溃并非由 $\mathbb{E}_{\pi_b}[e^2]$ 主导，而是由倾斜后**上尾正向误差与高估值的协方差积分**主导！
  2. **同数据集成（`Eisenstein 2312.09244`）与过渡级切分的共谋盲区**：同数据训练的 Critic 集成共享有限样本 Bellman 噪声耦合；过渡级随机切分跨越同一条轨迹产生时间自相关泄漏——唯有**按完整轨迹/回合 ID 严格互斥切分的交叉折 Critic（Trajectory-Split Cross-Fitting）**能干净分离有限样本倾斜过拟合（并辅以跨家族 `Q` vs `V(T)` 拆解共享架构偏置）。

### 三、核心机制（`CFTA`，全局锁单一版本，遵守 G29 & G30）

1. **轨迹级交叉折拟合（遵守 G29）**：按完整轨迹/回合 ID 将离线数据集 $\mathcal{D}$ 互斥划分为 $M=4$ 折，拟合 $M$ 个独立折 Critic $\{\hat Q^{(1)}, \dots, \hat Q^{(4)}\}$ 与行为动作提议分布 $\hat\pi_b(\cdot|s)$。
2. **锁定审计网格（显式声明设计常数，遵守 G30，禁称“零超参”）**：固定温度网格 $\mathcal{B} = \{0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0\}$，每状态采样 $N_a = 64$ 个候选动作（32 个来自 $\hat\pi_b(\cdot|s)$ + 32 个局部高斯扰动 $\sigma=0.1$ 并截断至动作边界）。
3. **交叉折策略倾斜统计量**：对任意有序折对 $A \neq B$ 与温度 $\beta \in \mathcal{B}$，用折 $A$ 构造倾斜权重 $w_A(a|s;\beta) \propto \exp(\hat Q^{(A)}(s,a)/\beta)$，计算：
   - **折内预测增益**：$\hat\Delta_{\text{in}}(s;\beta) = \frac{1}{M}\sum_A \big(\mathbb{E}_{w_A}[\hat Q^{(A)}] - \mathbb{E}_{\hat\pi_b}[\hat Q^{(A)}]\big)$
   - **折外核实增益**：$\hat\Delta_{\text{out}}(s;\beta) = \frac{1}{M(M-1)}\sum_{A\neq B} \big(\mathbb{E}_{w_A}[\hat Q^{(B)}] - \mathbb{E}_{\hat\pi_b}[\hat Q^{(B)}]\big)$
   - **交叉折倾斜缺口**：$\mathcal{G}_{\text{tilt}}(s;\beta) = \hat\Delta_{\text{in}}(s;\beta) - \hat\Delta_{\text{out}}(s;\beta)$
4. **双下游算法协议**：
   - **协议 1（零仿真器 Critic / 检查点选型）**：以跨温度峰值折外验证增益 $S_{\text{CFTA}} = \max_{\beta \in \mathcal{B}} \mathbb{E}_{s \sim \mathcal{D}}[\hat\Delta_{\text{out}}(s;\beta)]$（配合过拟合比 $\mathcal{G}_{\text{tilt}}/\max(\hat\Delta_{\text{in}}, \epsilon)$）排序候选 Critic/检查点，直接预测闭环提取最优者；
   - **协议 2（逐状态 Goodhart 峰自适应提取 `CFTA-AWR`）**：每状态选取 $\beta^*(s) = \arg\max_{\beta \in \mathcal{B}} \hat\Delta_{\text{out}}(s;\beta)$（若 $\max \hat\Delta_{\text{out}}(s;\beta) \le 0$ 则退回保守最大 $\beta$），用 $w^*(a|s) \propto \exp(\bar{A}(s,a)/\beta^*(s))$ 做 AWR 策略提取，**彻底免除人工标定悲观系数 $\lambda$**。

### 四、拟规划正文 5 个核心图表槽位（严格对齐 ICML 2027 Main Track）

1. **Fig. 1（机理显微镜与定调双联图）**：左图为 **Iso-MSE 残差尾部置换反例**（`Bulk MSE / SBV / PBV / Spearman ρ` 完全不变，而 `CFTA` 折内-折外曲线精准定位 Goodhart 峰与崩塌区）；右图为真实 MuJoCo 仿真器 Oracle 审计下 `IQL` 与 `ADAC` $\hat V(\hat T)$ 随 $1/\beta$ 收紧的真实回报倒 U 曲线与 `CFTA` $\hat\Delta_{\text{out}}(\beta)$ 的精准贴合。
2. **Table 1 / Fig. 2（主对比：2 套公开基准 × 真实 Critic 池选型）**：在 **Minari/D4RL**（`hopper / walker2d / halfcheetah` × `medium / medium-replay / medium-expert`）与 **OGBench**（`antmaze-medium / pointmaze-medium / cube-single-play`）上，构建每任务 24–32 个真实 MLP 检查点池（`IQL / CQL / TD3+BC / FQE / ADAC-V(T)`），对比 `CFTA` 与全部选型基线（`TD-MSE`、`SBV`、`PBV/LSTD-Tournament`、`Spearman ρ`、`Same-Data Ensemble LCB`、`Random`）的 **Top-1 Extraction NFoO** 及 **Random-Centered Excess NFoO**（附轨迹簇 95% CI）。
3. **Fig. 3（内部机理直接测量：仿真器 Oracle OOD 动作审计与 `ADAC` 解剖）**：在真实 MuJoCo/OGBench 状态上调用真物理引擎展开 1 步及闭环 MC 回报 $Q^{\pi_b}(s,a)$，① 绘制 $\mathcal{G}_{\text{tilt}}$ vs 真实提取高估散点相关；② 将总高估拆分为“有限样本倾斜噪声（折间捕获）”与“跨架构共有偏置（`Q` vs `V(T)` 跨族捕获）”；③ 直接度量 `ADAC` 动力学预测误差沿 $\nabla_{s'}\hat V$ 的余弦对齐度。
4. **Fig. 4（第二正交轴与难度阶梯：`CFTA-AWR` 闭环提取与覆盖率压力阶梯）**：按数据集质量/覆盖阶梯（`medium-expert → medium → medium-replay` + `OGBench sparse`），对比 `CFTA-AWR`（逐状态 $\beta^*(s)$）vs `Fixed-β AWR`、`Global Cross-Fold β*`（`HedgeTune` 式全局峰）、`Uniform Ensemble LCB`（扫 $\lambda \in \{0.5, 1, 2, 4\}$）、`TD3 Action-Noise Smoothing` 及 `ASPC`（`2508.19900`）的闭环归一化回报（同时守住 `medium-expert` 非劣效护栏）。
5. **Table 2（代表任务精简消融 + G27/G37 统计校准表）**：仅在 2 个代表非饱和任务（`hopper-medium-replay` + `antmaze-medium`）上完成 4 项刀口消融（轨迹切分 vs 过渡切分 vs 同数据集成；逐状态 $\beta^*(s)$ vs 全局 $\beta^*$；折数 $M\in\{2,4,8\}$；提议动作数 $N_a\in\{16,64,128\}$）并同表报告 G27 零效应 FPR 与 G37 双侧孪生折校准结果。

---

### 五、精确可执行的 Stage-0a & Stage-0b 实验合同（供总管派发独立实验对话）

> **全局硬约束（G1–G37 / G42–G43）**：
> - **精度与硬件（G12）**：严格 `torch.float32`（显式设 `torch.backends.cuda.matmul.allow_tf32 = False` 与 `torch.backends.cudnn.allow_tf32 = False`，禁 bf16/fp16）；同一实验全对比臂必须跑在**同一张物理 GPU** 上（Colab L4/T4 或 4090D）；原子写无 BOM UTF-8 JSON；严禁删生成 JSON 的 `.py` 脚本（G35）。
> - **防泄漏与样本独立（G5/G6/G29）**：`probe_seeds = [0, 1]` 与 `holdout_seeds = [101, 202, 303]` 严格互斥；上卡前必过 `tier1_harness.assert_zero_t0_leakage` 与 `assert_arm_parity`；**所有交叉折切分与 95% Bootstrap CI 严格按完整轨迹/回合 ID 聚类**，严禁按 transition 切分或逐样本 iid $t$ 检验。
> - **模型合规（反禁区）**：全线仅使用标准 MLP Critic / Gaussian MLP AWR Actor / MLP 动力学集成，**严禁引入任何 flow/diffusion 动作头或 3B+ 基模**。

#### Stage-0a：零效应负对照、等 MSE 置换反例与 G37 双侧孪生校准（~0.3–0.5 GPUh）

1. **实验 A1 — G27 零效应负对照（Oracle + 对称独立噪声）**：
   - 在可控连续/离散 MDP（$|S|=50, |A|=20$ 表格随机 MDP + 6D 线性二次控制 MDP，具有解析真值 $Q^{\pi_b}$）上构造独立无偏带噪折 Critic $Q^{(m)} = Q^* + \varepsilon_m$（零 OOD 正偏对齐）；
   - 运行 200 次蒙特卡洛重复，检验 `CFTA` 倾斜缺口检验的名义 $\alpha=0.05$ 误报率（FPR）与 $\beta^*$ 是否无虚假保守退化。
2. **实验 A2 — G27 等 MSE 残差尾部置换反例（直击 `SBV/PBV/TD-MSE` 盲区）**：
   - 在上述可控 MDP 上生成 100 对 Critic $(\hat Q_{\text{safe}}, \hat Q_{\text{hack}})$，满足：**同一套残差幅值集合**（严格相等的整体 Bellman MSE $|\Delta\text{MSE}| < 10^{-6}$、相等的残差方差、相等的整体动作 Spearman $\rho$ 差 $<0.01$），仅通过状态内动作残差置换改变 Top-5% 高估值动作的误差正负号；
   - 同场对比 `Bulk Bellman MSE`、`SBV (2302.00141)`、`PBV (2610.35748)`、`Bulk Spearman ρ` 与 `CFTA` 区分两者的 AUROC 与选型 Top-1 Regret。
3. **实验 A3 — G37 双侧有限样本孪生正对照**：
   - 将有限离线轨迹随机切半为同分布孪生折 $(N_{\text{foldA}}, N_{\text{foldB}})$，校验 `CFTA` 双侧有限样本误拒率上界（条件与全样本区间上界均 $\le 0.05$ 容差带内）。
- **Stage-0a 硬通过 / 止损门槛**：
  - **PASS**：A1 零效应 FPR $\le 5\%$（95% 上界 $\le 10\%$）；A2 等 MSE 置换反例中 `Bulk MSE / SBV / PBV` 全线盲视（$\text{AUROC} \le 0.60$）而 `CFTA` 达 **$\text{AUROC} \ge 0.90$**；A3 孪生正对照 `g37_release_ok = true`。
  - **STOP**：任一条未达标 $\implies$ **0.5 GPUh 内立即止损**，不进入 Stage-0b！

#### Stage-0b：公开数据集实测显微镜 + 最毒 `Veto-1` 平凡基线对决（~2.0–3.0 GPUh）

1. **公开基准载体（2 套机理差异化任务，严格遵守 G43 & ≤2 套件）**：
   - **套件 1（Minari / D4RL 连续控制）**：`hopper-medium-replay`（低/中质量混合行为策略、非饱和分辨区；附 `hopper-medium-expert` 作护栏检查）；
   - **套件 2（OGBench 状态控制）**：`antmaze-medium`（稀疏长程目标导航控制，非地图建图 SLAM；若遇地板死区则切换 `walker2d-medium-replay` / `cube-single-play` 并如实披露）。
   - 依赖检查：`pip install minari gymnasium[mujoco] ogbench`（纯 PyTorch FP32，规避旧版 `mujoco_py` 崩溃）。
2. **真实候选 Critic 池（每任务 16–20 个标准 MLP 检查点，`probe_seeds = [0, 1]`）**：
   - `IQL`（expectile $\tau \in \{0.5, 0.7, 0.9\}$ × epochs $\{50\text{k}, 200\text{k}, 500\text{k}\}$）；
   - `CQL`（保守权重 $\alpha \in \{0.1, 1.0, 5.0, 10.0\}$）；
   - `TD3+BC`（2 档 $\alpha$）+ `FQE`（2 档正则）；
   - **`ADAC` 风格动力学+状态值评估器 $\hat V(\hat T(s,a))$**（5-member MLP 动力学模型 + 离线 IQL $V(s)$，不含扩散动作头，2 档动力学正则）。
3. **直接物理仿真器 Oracle 动作审计**：
   - 在每任务 200 个留出状态 × 每状态 32 个近支持/OOD 扰动动作上，通过真实 MuJoCo/OGBench 引擎前向 rollout 计算真实 $Q^{\pi_b}(s,a)$，直接测量各 Critic 与 `ADAC` $\hat V(\hat T)$ 的真实提取高估、动力学误差与 $\nabla_{s'}\hat V$ 余弦对齐度。
4. **最毒 `Veto-1` 平凡基线（同卡同数据全披露，G4/G8/G30）**：
   - **选型轴**：① `Bulk Held-Out TD-MSE`；② `SBV`（`2302.00141`，去双采样偏差）；③ `PBV`（`2610.35748`，成对 Bellman 锦标赛）；④ `Bulk Action Spearman ρ`；⑤ **`Same-Data Ensemble LCB`**（`2310.02743 / 2312.09244`，同数据训练 $M=4$ 集成）；⑥ **`Random Selector`**（同步汇报 `Random-Centered Excess NFoO`，防高原假象）。
   - **提取轴**：① `Fixed-β AWR`（$\beta \in \{0.1, 0.3, 1.0, 3.0, 10.0\}$ 标称与中位）；② **`Global Cross-Fold β*`**（`HedgeTune` 式全局峰，剥离逐状态 $\beta^*(s)$ 净增益）；③ **`Uniform Ensemble LCB`**（$\mu_Q - \lambda\sigma_Q$，$\lambda \in \{0.5, 1.0, 2.0, 4.0\}$）；④ **`TD3 Action-Noise Smoothing`**（$\mathbb{E}_\epsilon[\hat Q(s,a+\epsilon)]$）。
- **Stage-0b 硬通过 / 止损门槛**：
  - **PASS（进 Tier-1 全套件 5-seed 扩跑）**：
    1. 最强离线选型基线（`SBV / PBV / Same-Data LCB`）Top-1 Extraction NFoO $\le 88\%$（存在真实未饱和余量），且 `CFTA` 在两任务上相对最强基线取得 **$\ge +5.0\text{ pp}$ Top-1 Extraction NFoO 净胜**（且 Random-Centered Excess NFoO 严格为正）；
    2. 仿真器 Oracle 审计实证 $\mathcal{G}_{\text{tilt}}$ 与真实提取高估显著正相关（$r \ge 0.50$），且 `ADAC` $\hat V(\hat T)$ 暴露显著 OOD 提取遗憾（$\ge 10\text{ pp}$）或动力学-梯度对齐效应；
    3. 提取轴上 `CFTA-AWR` 相对默认 `Fixed-β AWR` 与未调优默认 `Uniform Ensemble LCB ($\lambda=1.0$)` 取得 $\ge +3.0$ 归一化回报增益（或零 $\lambda$ 调参追平 Oracle 最优 $\lambda$ LCB）。
  - **STOP（立即止损回传总管，不烧 Tier-1 卡时）**：若 ① 基线选型已 $\ge 92\%$ 饱和无余量；或 ② `CFTA` 相对 `PBV / SBV / Same-Data Ensemble LCB` 净胜 $< +5.0\text{ pp}$；或 ③ 仿真器 Oracle 审计显示低 Bellman 误差 Critic 与 `ADAC` $\hat V(\hat T)$ 均无显著 OOD 提取高估（$<5\text{ pp}$）。

### 六、合理探索分支与终极否决线

- **若第一版机制偏弱，保留的 1–2 条探索备选（须经总管拍板）**：
  1. **跨架构交叉折（Cross-Family Tilt Audit）**：若单架构（全 MLP）轨迹切分在极远 OOD 区仍残留共享归纳偏置，将折对升级为**异构折对（MLP Critic + 随机先验 / LayerNorm-ResNet 或 Direct-$Q$ vs $\hat V(\hat T)$）**，直接捕获共享架构 OOD 幻觉；
  2. **置信下界稳健峰（Variance-Damped Goodhart Peak）**：在状态采样噪声大时，用 $\arg\max_{\beta \in \mathcal{B}} \big(\hat\Delta_{\text{out}}(s;\beta) - z_{\text{traj}}\,\hat\sigma_{\text{fold}}(s;\beta)\big)$ 稳定逐状态 $\beta^*(s)$ 估计。
- **终极否决线**：若 Stage-0a 零效应或等 MSE 置换反例失败，或 Stage-0b 证实真实离线 RL Critic 在 `Minari/D4RL` 与 `OGBench` 上不存在显著的“低 Bellman 误差但高提取崩塌”剪刀差，或 `Same-Data Ensemble LCB` / `PBV` 已直接打平 `CFTA`，则判定根本立足点不成立，彻底否决并无缝切换候选 2 `AR105-02`。

### 七、双路撞车查重汇总与差异边界（详见 `novelty_audit_log.json`）

- **查重评级**：**`YELLOW`（零 `RED` 撞车）**，由 2 路无共享上下文 `research` 子代理合计 19 条查询覆盖 `Q1–Q5` + 5.7 万篇 `P-Accept`（ICML/ICLR）预取并经 `--verify-ids` G36 核验落盘。
- **核心中度近邻切割边界（均已设 `cited: true` 并纳入必测基线）**：
  - `ASPC`（`2508.19900`, ICLR 2026）：训练期二阶双层全局缩放，无离线 Critic 审计与逐状态交叉折 Goodhart 峰；
  - `HedgeTune`（`2506.19248`）：LLM 推理期单代理 BoN/BoP 全局峰，无离线 RL Bellman Critic、无轨迹切分交叉折与逐状态 $\beta^*(s)$；
  - `CriticHack`（`2610.02527`）：视觉 VLM 奖励 + 图像重渲染诊断，本案将其推广至无 VLM/无渲染通用离线 RL Critic 并补齐建设性选型与提取协议；
  - `SBV`（`2302.00141`）& `PBV`（`2610.35748`）：行为分布整体 Bellman 误差选型，本案揭示并克服其对上尾倾斜协方差的结构性盲区；
  - `Coste`（`2310.02743`）& `Eisenstein`（`2312.09244`）：LLM 同数据奖励集成与固定 $\lambda$ 悲观罚，本案以轨迹级交叉折破除数据耦合与手调 $\lambda$。

---

## 候选 2 预告（`AR105-02`，待第 2 波深化与双路查重）

- **暂定名**：**`CN-Logit` — 零基线天花板压缩：为何置换基线会系统性反转稀疏自编码器与概念表征评测榜单（`SAEBench` × `TWIN` 深度反演）**
- **ICML 2026 初筛 `search-peers`**：`top-10 mean_sim = 0.188`（`track=main`, `position_anchors=0/10`）。
- **核心切口**：承接 `Concept-Conditioned Scores Can Rank Sparse Dictionaries Without Using the Concepts`（ICLR 2027 3.33, `aD1zhekGUI`）与 `SAEBench`（ICML 2025），证明简单的随机标签置换减法 $S - S_{\text{null}}$ 与 Z-score 会因不同宽度/稀疏度 $L_0$ SAE 的容量相关零基线压缩（Ceiling Compression：$1 - S_{\text{null}}(D)$ 收缩）与异方差零方差而**二次反转**真实概念恢复排序；拟提出容量校准超额对数几率 `CN-Logit`，零预训练直接审计 `Pythia-160M / Gemma-2-2B` 公开 `SAEBench` 权重与植入真值叠加基准（~2–6 GPUh）。
- **第 2 波前置排雷点**：启动 `AR105-02` 前先核查 `aD1zhekGUI` 原文 §4 是否已覆盖置换归一化/Z-score 失效，以及 `SAEBench` held-out 线性探针 vs `TPP/SCR` 的具体零分布机理。
