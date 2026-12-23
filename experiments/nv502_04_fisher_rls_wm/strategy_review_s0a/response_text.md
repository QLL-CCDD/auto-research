确认：刚才评估的课题确为 `NV502-04`。以下为原样重发的完整独立评估正文（已保留 `Subject-SHA256` 绑定行、六维可直接引用判断、全部一手文献链接与末尾独立 `Decision` 行）：

Subject-SHA256: cb96d9fbf1ba7348a4e9949921224ee995bdfeeaaa67310bf7fb7fc6bec49063

### 核心判断总览

对课题 `NV502-04`（[idea_card.md](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/nv502_04_fisher_rls_wm/idea_card.md)、[scope.json](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/nv502_04_fisher_rls_wm/scope.json)、[novelty_audit_log.json](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/nv502_04_fisher_rls_wm/novelty_audit_log.json)）的独立战略评估结论为：**当前处于 `0.00 GPUh` 纯纸面阶段，且存在架构级天花板受限（`TD-MPC2` 默认 $H=3$ 短视野高度锁死冻结 $Q$）、state-based DMControl 下物理状态空间 RLS 极易碾压潜空间方法、以及 `Fisher-RLS` 数学公式与官方源码细节错位三大硬风险；现阶段不应直接放行原题完整研发，也不宜无实测凭空止损或盲目转向，只宜在严格单套 DMControl 边界内做一次封顶 `<= 0.40 GPUh / 1800s CPU` 的纯无学习基线 + `Dynamics Oracle` + 检查点体检判别。**

---

### 缺件与审计瑕疵清单（需明确标出）

1. **实测证据完全缺失（当前实测：`0.00 GPUh`）**：官方 `nicklashansen/tdmpc2` 检查点（`mt30`/`mt80`）的实际可用档位与 `latent_dim`/`simnorm_dim`/温度 $\tau$、SimNorm 真实稀疏度分布、FP32（`allow_tf32=False`）下 MPPI 单回合墙钟耗时、DMControl 强偏移掉点、`True-Physics Dynamics Oracle` 上界与任何无学习基线数据均为**未核项**。
2. **查重报告存在模型降级与关键近邻漏检**：[novelty_audit_log.json](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/nv502_04_fisher_rls_wm/novelty_audit_log.json) 中两路检索子代理（Searcher A/B）均使用了 `"model": "flash"`（未用主推理模型），且**遗漏了直接面向 `TD-MPC2` 动力学偏移测试时低秩适配的核心近邻 `CLAW`（arXiv:2609.12278）**、经典目标失配文献 Lambert et al. (2020) 与 Koopman-MPC 闭式在线辨识基线 Korda & Mezić (2018)。
3. **核心文献真源未闭环核验**：[novelty_audit_log.json](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/nv502_04_fisher_rls_wm/novelty_audit_log.json) 中 3 篇关键对照（`OpenReview:r5DF75OXlT` ALRA、`DOI:10.5281/zenodo.20162473` Better Predictions, Worse Plans、`OpenReview:PQtwLElwdg` SC2-WM）仍为 `"g36_verified": false`。
4. **源码结构核查缺件**：立项文档将动力学末层简化为“线性层 $W_{\text{dyn}}^{\text{out}}$ 后直接接 `SimNorm`”，但公开源码显示 `TD-MPC2` 使用的是 `NormedLinear`（`Linear -> LayerNorm -> SimNorm`），`LayerNorm` 对 `SVD` 输出基 $U_k$ 与 `enc`/`_dynamics` 预激活规范偏移（gauge offset）的影响均未在方案中交代。

---

### 六维逐项独立评估

#### 1. 最近直接近邻

> **可直接引用判断**：`NV502-04` 处于“冻结世界模型测试时极少步适配”与“冻结表征 + 闭式递归最小二乘（RLS）”两条拥挤赛道的交汇处；虽然尚未检索到与“TD-MPC2 预激活分块 Softmax Fisher-RLS”逐项重合的公开论文，但其方法本体在优化侧等价于带遗忘因子与固定正则先验的单步在线高斯-牛顿 / 递归迭代重加权最小二乘（Online Gauss-Newton / Recursive IRLS for Multinomial Softmax），而在世界模型测试时适配侧已面临 `ALRA`、`FDT+LRA`、`CLAW`、`ACTUS`、`Sandwich-Residuals`、`Few-Shot Residual Adaptation` 与 `OpTTA` 等高密度近期近邻的包围——**如果不能在实测中对“动作仿射 + 欧氏 RLS + 状态空间 RLS”展现出明确且不可替代的闭环优势，差异化将迅速坍缩为“给已知在线 Softmax 二阶更新套一个 TD-MPC2 壳”。**

- **支持来源（已有公开结果）**：
  - **TD-MPC2（2024）**：Hansen et al., *TD-MPC2: Scalable, Robust World Models for Continuous Control*, ICLR 2024, https://arxiv.org/abs/2310.16828 ，代码库 https://github.com/nicklashansen/tdmpc2 。Section 3 Eq. (5) 定义分组 Softmax `SimNorm`（$\tilde{z}=[g_1,\dots,g_L],\; g_i=\operatorname{softmax}(z_{i:i+V}/\tau)$，`simnorm_dim=8`），默认 MPPI 规划为 `horizon=3, iterations=6, num_samples=512, num_pi_trajs=24`；适用边界：提供本课题的冻结底座，不含测试时物理辨识。
  - **ALRA（2026）**：Soni et al., *ALRA: Action-Latent Residual Adaptation for World Models*, NeurIPS Workshop, https://openreview.net/forum?id=r5DF75OXlT 。冻结编码器与预测器，仅在动作嵌入加 210 参数仿射残差；在 PointMaze-Medium 的 $50\times$ 阻尼、$0.2\times$ 质量、$10\times$ 质量偏移下追平或超越千万级参数微调；适用边界：需在线梯度更新且针对动作可补偿类偏移，未在复杂多关节力矩 locomotion（DMControl）上公开实测（**未核项**）。
  - **FDT+LRA（2026）**：Ujjawal et al., *Learn Structure, Adapt on the Fly: Multi-Scale Residual Learning and Online Adaptation for Aerial Manipulators*, IROS 2026, https://arxiv.org/abs/2603.11638 。将冻结潜表征与在线线性闭式 RLS（Latent Residual Adapter）结合以实时补偿载荷/结构突变；适用边界：面向物理变量令牌化 Transformer 的欧氏潜空间，非 SimNorm 单纯形。
  - **CLAW（2026，原查重漏检）**：Palafox & Fridovich-Keil, *Amortized Low-Rank Adaptation for Model-Based Reinforcement Learning*, https://arxiv.org/abs/2609.12278 。针对含 TD-MPC2 在内的世界模型，在少量测试时转移上通过前向超网络生成 LoRA 适配器以应对动力学/奖励偏移；适用边界：需在多环境族上联合预训练超网络，不满足本课题 0-GPU 预训练约束，但直接覆盖同一应用场景。
  - **ACTUS / Few-Shot Residual / Sandwich-Residuals / JEPA-TTT / OpTTA（2026）**：https://arxiv.org/abs/2611.23620 （逆向冻结世界模型估计动作偏移并给 Cramér-Rao 界）、https://arxiv.org/abs/2611.13592 （双点少样本残差微调）、https://arxiv.org/abs/2609.21740 （预测器前后轻量残差梯度微调）、https://arxiv.org/abs/2610.00722 （持续回放池测试时训练）、https://arxiv.org/abs/2610.35636 （在 TTA 目标中显式注入规划乐观代价项）；适用边界：除 ACTUS 外多依赖反向传播或回放池，但 OpTTA 直接质疑纯预测误差最小化（含本课题 KL 代理）对规划的有效性。
  - **经典在线自然梯度 / Softmax 二阶更新（1998, 2007）**：Amari, *Natural Gradient Works Efficiently in Learning*, Neural Computation 10(2), 1998, https://doi.org/10.1162/089976698300017746 ；Hazan, Agarwal & Kale, *Logarithmic Regret Algorithms for Online Convex Optimization*, Machine Learning 69, 2007, https://doi.org/10.1007/s10994-007-5016-8 （Online Newton Step，针对指数凹如 Softmax 交叉熵损失维持二阶曲率预条件阵，其局部 Fisher/Hessian 恰为 $\operatorname{diag}(p)-pp^\top$）；适用边界：通用在线凸/统计优化基础算子，并非本课题新发现。

---

#### 2. 最强无学习方法

> **可直接引用判断**：在 `NV502-04` 选定的首套主力基准——**state-based DMControl 力矩控制**上，最强无学习/零反传竞争对手并不是“欧氏潜空间 RLS”，而是**“物理观测状态空间 10 行线性残差 RLS + 官方冻结 `enc` 重编码”**与**“去先验/调方差 MPPI + 动作空间闭式仿射校准”**的组合。因为 state-based DMControl 直接暴露低维广义坐标与速度 $s_t=(q_t,\dot{q}_t)$（17–78 维），刚体动力学偏移（质量、阻尼、摩擦、外力）在物理加速度/速度增量空间几乎天然低维线性，且经冻结 `enc(\hat{s}_{t+1})` 重编码后 **100% 自动落在 SimNorm 流形内部、零尾噪、零潜空间子空间猜测误差**；该基线极有可能把 `True-Physics Dynamics Oracle` 的可恢复余量吃到 `< 5%` 以内，从而直接杀死潜空间 `Fisher-RLS` 的存在必要性。

- **支持来源（已有公开结果 + 推论）**：
  - **Neural-Fly（2022）**：O'Connell et al., *Neural-Fly Enables Rapid Learning for Agile Flight in Strong Winds*, Science Robotics 2022, https://arxiv.org/abs/2205.06908 。提出带 $\mathcal{L}_2$ 阻尼正则（$-\sigma\hat{a}$）的复合自适应预测误差闭式律（无须严格持续激励即可保证有界性），在显式物理状态/力残差空间实现秒级在线适配；适用边界：要求显式物理状态可观（这恰好在 state-based DMControl 上完全满足，但在纯像素输入上不满足）。
  - **Koopman-MPC（2018）**：Korda & Mezić, *Linear predictors for nonlinear dynamical systems: Koopman operator meets model predictive control*, Automatica 2018, https://arxiv.org/abs/1611.03537 （Section 5, Eq. (24)）。利用可观测状态字典 + 闭式线性最小二乘即可在低维连续控制中构建高质量 MPC 预测器；适用边界：状态可观、连续光滑或分段光滑物理动力学。
  - **Better Predictions, Worse Plans（2026）**：Di Prodi & Porr, *Better Predictions, Worse Plans: Persistent Test-Time Adaptation of JEPA World Models under Dynamics Shift*, Zenodo 2026, https://doi.org/10.5281/zenodo.20162473 （原文细节未逐页核验，为**部分未核项**）。已有公开摘要指出纯预测精度提升未必带来更好规划，且直接调整/鲁棒化冻结规划器（如去掉过时先验、扩大 MPPI 探索方差）本身往往是极强基线；适用边界：基于冻结世界模型 + 采样规划器（CEM/MPPI）的动力学偏移设定。
  - **ALRA（2026）**：https://openreview.net/forum?id=r5DF75OXlT 。证实仅 210 参动作空间仿射校准就能覆盖 $50\times$ 阻尼与 $0.2\times$ 质量偏移；适用边界：动作缩放/偏置可主导的动力学偏移。

---

#### 3. 跨范式替代

> **可直接引用判断**：如果最终工程/科学目标是“让机器人在 5–30 步交互内恢复强物理偏移下的闭环控制”，**“冻结 $R,Q,\pi$、只修世界模型动力学”本身可能是选错了主战场**。跨范式替代至少有三条更直接且已获广泛验证的路线：（1）**规划/价值联合感知适配**（在测试时把规划回报/乐观代价或 $Q$ 值误差纳入更新，解决 $H=3$ 终端 $Q$ 错配）；（2）**隐变量上下文推断 / 特权信息蒸馏（RMA / CLAW 类）**（把动力学识别前置为离线特权对齐或超网络摊销，测试时前向零优化适配）；（3）**元学习快速适应（GrBAL / MAML-MBRL）**或**无世界模型显式自适应控制（物理残差 RLS + 经典控制/直接策略）**。这些替代方案与 `NV502-04` 的根本分界在于：它们承认“强物理偏移会同时改变最优价值地形 $Q^*(s,a)$ 与最优策略拓扑”，而 `NV502-04` 硬锁定了冻结 $Q/\pi$。

- **支持来源（已有公开结果）**：
  - **Objective Mismatch in MBRL（2020）**：Lambert et al., *Objective Mismatch in Model-Based Reinforcement Learning*, L4DC 2020, https://arxiv.org/abs/2002.04523 。系统证明一步预测似然/误差最小化与下游控制回报最大化之间存在结构性目标失配，全局更准的模型在策略轨迹附近仍可导致控制变差；适用边界：所有“先拟合一步动力学、再用冻结控制器规划”的两阶段 MBRL 框架。
  - **OpTTA（2026）**：Mete, Kalathil & Kumar, *Adapt for Planning, Not Just Prediction: Optimistic Test-Time World Model Adaptation*, https://arxiv.org/abs/2610.35636 。通过将目标可达性/规划代价引入测试时适配目标，直接超越纯预测误差 TTA；适用边界：测试时可访问规划代价函数与梯度更新。
  - **RMA（2021）**：Kumar et al., *RMA: Rapid Motor Adaptation for Legged Robots*, RSS 2021, https://arxiv.org/abs/2107.04034 。通过两阶段特权训练 + 本体感觉历史上下文编码器，在足式机器人载荷/摩擦/地形突变下实现零梯度实时适配；适用边界：需离线域随机化训练（违背本课题 0-GPU 预训练约束，但在机器人顶会 RSS/IROS 中是绕不开的跨范式标杆）。
  - **GrBAL（2019）**：Nagabandi et al., *Learning to Adapt in Dynamic, Real-World Environments Through Meta-Reinforcement Learning*, ICLR 2019, https://arxiv.org/abs/1803.11347 。基于元学习的在线动力学模型快速适配，在缺腿、摩擦突变等场景数步内恢复控制；适用边界：需元训练阶段。
  - **CLAW（2026）**：https://arxiv.org/abs/2609.12278 。联合预训练超网络生成 TD-MPC2 测试时 LoRA 适配器；适用边界：需联合预训练，不适用于纯冻结官方现成权重。

---

#### 4. 数学可辨识性与敏感性

> **可直接引用判断**：相比已止损的 `NV502-03`，`NV502-04` 确实在局部 $\theta=0$ 处修补了 `clr(z+eps)` 的对数奇异与先验衰减漏洞（稳态先验 $H_t = \lambda I + S_t \succeq \lambda I$ 严格正定，一阶梯度与二阶 Hessian 表达式在 $\theta=0$ 处代数正确），但**仍存在四处足以导致机制失效或退化的数学/架构暗礁**，均为高危推论且急需实测证伪：
> 1. **静态 $\theta=0$ 线性化的“大偏移反向过冲”陷阱**：方案全程在标称点 $\theta=0$（即 $z_{t+1}^{\text{nom}}$）处计算 $G_t$ 与 $e_t$，而非迭代更新 $z_{t+1}(\theta)$。若 `SimNorm` 真的高度稀疏（例如 $z_{t+1,g}^{\text{nom}} \approx [0.99, 0.001, \dots]$），当强物理偏移将真实观测推至另一顶点 $z_{t+1,g}^{\text{obs}} \approx [0.001, 0.99, \dots]$ 时，分母曲率 $G_{t,g} \to 0$（最大特征值 $\sim 0.01$），而分子残差 $e_{t,g} \sim O(1)$——**此时 $G_t$ 不会“稳健加权”，反而严重低估真实 KL 曲率（真实路径中点曲率为 $0.25$），使解退化为仅靠人工超参 $\lambda$ 强撑的大步长过冲**；反之，若官方检查点的 `SimNorm` 在 MSE 损失训练下并不稀疏（各槽位接近均匀），则 $G_t$ 在单纯形切空间上近似标量乘单位阵，**Fisher-RLS 在数学上退化为普通欧氏 RLS**。
> 2. **`NormedLinear` 夹层 `LayerNorm` 破坏 $W_{\text{dyn}}^{\text{out}}$ 的 SVD 几何解释**：公开源码 `tdmpc2/common/layers.py` 显示 `_dynamics` 末层为 `NormedLinear(..., act=SimNorm)`，前向顺序为 `Linear -> LayerNorm -> SimNorm`。直接对 $W_{\text{dyn}}^{\text{out}}$ 做 SVD 忽略了紧随其后的 `LayerNorm` 逐维缩放 $\gamma_{\text{LN}}$ 与全局中心化标准化，因此左奇异向量 $U_k$ 并非 `SimNorm` 真正预激活空间的主方向。
> 3. **自主漂移基 $\phi_{\text{drift}} = l_{t+1}^{\text{nom}} - l_t$ 存在跨网络规范模糊（Gauge Ambiguity）与多步递推未定义问题**：Softmax 对每组加任意常数 $c_g \mathbf{1}_V$ 严格不变，且 TD-MPC2 仅监督 `SimNorm` 后的 $z$（从不监督预激活 $l$），因此 `enc` 末层输出 $l_t^{\text{enc}}$ 与 `_dynamics` 末层输出 $l_{t+1}^{\text{nom}}$ 之间存在未对齐的组内均值偏移与不同 `LayerNorm` 尺度；同时 $l_{t+1}^{\text{nom}} = l_0(z_t, a_t)$ 本身包含标称动作效应，且多步 rollout（$h=1\dots H$）中 $l_{t+h}$ 取修正前还是修正后未经定义（取修正后会引入多步自反馈发散风险）。
> 4. **$H=3$ 终端冻结 $Q$ 主导规划导致的理论天花板锁死**：TD-MPC2 默认 $H=3$（$\gamma \approx 0.99$），规划轨迹总回报中 $\gamma^3 Q(z_3, a_3)$ 占比远高于 3 步即时奖励 $\sum_{h=0}^2 \gamma^h R(z_h,a_h)$。强质量/高阻尼偏移下，即使动力学误差清零（`True-Physics Dynamics Oracle`），过时的冻结 $Q$ 仍按标称物理估值并引导 MPPI 驶向在偏移物理下会摔倒或卡死的状态。

- **支持来源（已有公开结果 + 代码事实 + 推论）**：
  - **TD-MPC2 源码与论文（2024）**：https://arxiv.org/abs/2310.16828 （Section 3 Eq. (5)）及 https://github.com/nicklashansen/tdmpc2 (`common/layers.py` 中 `NormedLinear.forward`: `super().forward(x) -> self.ln(x) -> self.act(x)`；`config.yaml`: `horizon: 3, simnorm_dim: 8, latent_dim: 512`）。
  - **Simplicial Embeddings（2025/2026）**：Obando-Ceron et al., *Simplicial Embeddings Improve Sample Efficiency in Actor–Critic Agents*, ICLR 2026, https://arxiv.org/abs/2510.13704 。讨论了单纯形嵌入的稀疏性与温度依赖性，提示 SimNorm 稀疏度高度依赖具体实现与训练目标（**官方 `tdmpc2` 权重的实际稀疏度目前为未核项**）。
  - **TD-MPC2 规划与 OOD Q-query 耦合**：https://arxiv.org/abs/2310.16828 （MPPI 目标函数 $\sum_{h=0}^{H-1}\gamma^h R(z_h,a_h)+\gamma^H Q(z_H,a_H)$）；结合 Lambert et al. (2020, https://arxiv.org/abs/2002.04523 )，推论强动力学偏移下冻结 $Q$ 的 OOD 估值误差极可能压低 `True-Physics Dynamics Oracle` 上界。

---

#### 5. 真实成本窗口

> **可直接引用判断**：从算法本身看，0 GPUh 预训练 + 在线 $p\le 32$ Cholesky 求解（单步 $<0.05\text{ ms}$）确实属于极轻算力路线，但**真实墙钟瓶颈不在 RLS，而在严格 FP32（`allow_tf32=False`）下 `TD-MPC2` 大规模 MPPI 闭环推理（每环境步 6 次迭代 × 512 采样 × $H=3$ 步动力学 + 5-Q 集成评估）与官方大模型尺寸（若公开多任务权重仅为 48M/317M）叠加**：在 500 决策步/回合（DMControl 1000 步、`action_repeat=2`）下，1 个评估回合需执行约 $500 \times 6 \times 512 \times 3 \approx 4.6 \times 10^6$ 次潜状态前向推断；若是 48M 模型 + 禁用 TF32 的 FP32 串行环境，单回合可能耗时 15–40 秒，20 seeds × 3 任务 × 6 基线 × 4 偏移档位（1440 回合）仅串行就可能消耗 **6–16 小时**，直接击穿 Stage-0 `0.40 GPUh` 窗口！因此在不核实“官方公开权重最小可用尺寸（5M vs 19M vs 48M）+ 能否 `VectorEnv` 批量化 MPPI 推理 + 单回合 FP32 实测秒数”之前，所有预算估算都只是乐观推论。

- **支持来源（已有公开结果 + 推论 + 未核项）**：
  - **官方公开检查点与配置（2024）**：https://github.com/nicklashansen/tdmpc2 与 https://huggingface.co/nicklashansen/tdmpc2 。公开文档明确列出多任务评估示例 `mt80-48M.pt`、`mt30-317M.pt` 及 `mt30-48M.pt` 等大档位权重，默认 `num_samples=512, iterations=6, horizon=3, num_q=5`；**未核项**：Hugging Face 仓库中是否提供 `mt30-5M.pt` / 单任务 5M 检查点，以及单卡 L40S/4090 在 `allow_tf32=False` FP32 + 向量化环境下的确切吞吐（steps/sec）。
  - **授权边界核对**：当前已批准 Stage-0 上限 `0.75 GPUh / 3600s CPU`（建议首轮压在 `<= 0.40 GPUh / 1800s CPU`），且仅限 DMControl 单套基准；只要先用 **1 分钟体检 + 轻量 `n_probe=8~10` seeds × 2 任务 × 关键偏移切片**摸底，完全可以在 `<= 0.40 GPUh` 内拿到无歧义判别结果，切忌一开始就铺满 20 seeds × 3 任务 × 全网格。

---

#### 6. 顶会贡献

> **可直接引用判断**：按当前立项叙事（state-based DMControl + 冻结 TD-MPC2 + 预激活单步 Fisher-RLS），**即使跑出温和正收益，向 `RSS 2027` / `ICML 2027` 冲击的贡献纵深也偏薄、易遭两面夹击**：（1）在 **ML 顶会（ICML）**，审稿人会立即指出该递推式本质是已知的带阻尼/遗忘因子单步 Online Gauss-Newton for Softmax（无收敛性/遗憾界或非线性大偏移误差保证），且依赖单个具体框架 `TD-MPC2` 的 `SimNorm` 层，泛用性窄；（2）在 **机器人顶会（RSS/IROS）**，审稿人会质疑为何在状态完全可观的 3D 刚体 MuJoCo 中绕远路去 512 维黑盒潜空间做辨识而不是直接在物理状态空间做辨识（或为何不直接在更贴近真机/视觉遮挡的部分可观 POMDP 世界模型上验证），以及缺少真机或高保真物理系统闭环。**只有当实测同时证明两件事——① 官方 `TD-MPC2` 确有强 SimNorm 稀疏性导致欧氏/无加权方法显著崩坏，且 ② `Fisher-RLS` 在强非执行器偏移下对“动作仿射 + 物理状态 RLS + 去先验 MPPI”都打出不可替代的大幅净胜（且无偏移 0 退化）——该机制才具备 RSS/IROS 2027 扎实的录用说服力。**

- **支持来源（已有公开结果 + 推论）**：
  - **对标同赛道录用与预印本标杆**：`Neural-Fly` (Science Robotics 2022, https://arxiv.org/abs/2205.06908 )、`RMA` (RSS 2021, https://arxiv.org/abs/2107.04034 )、`FDT+LRA` (IROS 2026, https://arxiv.org/abs/2603.11638 )、`ACTUS` (2026, https://arxiv.org/abs/2611.23620 ) 均具备**清晰物理/理论保证（如稳定性/Cramér-Rao 界）或强视觉/真机验证**；反观 [scope.json](file:///C:/Users/33539/Desktop/auto/auto-research/experiments/nv502_04_fisher_rls_wm/scope.json) 所报 `peer_mean_sim = 0.1787` 虽勉强高于 0.15，但核心前提全无实测。

---

### 最可能否定当前路线的证据、最强未测方法与改判最小条件

1. **最可能否定当前路线的三项证据（按发生概率从高到低排序）**：
   - **头号杀手（冻结 $Q$ 锁死天花板）**：在 DMControl 强质量（如 $3\times\text{--}5\times$）/高阻尼/高滑移偏移下，即使把动力学换成 **100% 精确的 `True-Physics Dynamics Oracle`**（冻结 $R,Q,\pi$），闭环归一化回报提升仍 `< 12%`（甚至因 $H=3$ 终端冻结 $Q$ 在 OOD 姿态上误判而掉分）。若发生此情况，整条“冻结 $R,Q,\pi$、仅修动力学”路线被彻底证伪。
   - **二号杀手（物理状态空间 RLS + 冻结 `enc` 直接吃光余量）**：在 state-based DMControl 中，10 行物理状态残差 RLS + 冻结 `enc` 重编码（或叠加去先验 MPPI / 动作仿射校准）距 `True-Physics Dynamics Oracle` 缺口 `< 5%`，说明在状态可观基准上根本不需要在 512 维潜空间折腾 Fisher-RLS。
   - **三号杀手（`SimNorm` 并不稀疏或静态 $\theta=0$ 线性化过冲）**：实测发现官方 `TD-MPC2` 权重的 `SimNorm` 8 维组分布较平缓（例如每组最大概率中位数 `< 0.45`、近零尾部极少），导致 Fisher 权重 $G_t$ 退化为近似常数缩放，与欧氏潜空间 RLS 无本质差异；或者反之在强稀疏下，静态 $\theta=0$ 展开因 $G_t \to 0$ 发生剧烈过冲。
2. **最强未测方法**：
   - **物理状态空间 10 行线性增量 RLS（或带岭正则的 $\Delta \dot{q}$ 速度残差 RLS）+ 官方冻结 `enc` 重编码 + `num_pi_trajs=0` 调优 MPPI**（全零反传、全零流形越界、直接利用 DMControl 物理状态可观性）。
3. **能改变当前决定（升级为 `continue` 或转为 `pivot` / `stop`）的最小条件**：
   - **升级为 `continue`（进入 `Fisher-RLS` 实现与 Stage-0b）的最小必要条件（必须全部同时满足）**：
     1. 官方权重在 DMControl 力矩控制强非执行器偏移下掉点 $\ge 15\%$；
     2. `True-Physics Dynamics Oracle`（冻结 $R,Q,\pi$）相对无适配提升 $\ge 12\%$（证明仅修动力学确有足够天花板）；
     3. 所有无学习 Veto-1 基线（含去先验/调方差 MPPI、动作仿射闭式校准、物理状态空间 10 行 RLS + 冻结 `enc`、logit EMA、欧氏潜空间 RLS）中最强者距 `True-Physics Dynamics Oracle` 仍有 $\ge 8\%$ 明确可恢复缺口（留足空间让 `Fisher-RLS` 打出 $\ge +5\%$ 净胜）；
     4. 实测官方检查点 `SimNorm` 确有显著稀疏性（例如相当比例槽位处于近零尾部），且针对上述 `NormedLinear` `LayerNorm` 错位、`enc`/`_dynamics` gauge offset 与静态 $\theta=0$ 线性化大偏移饱和问题给出明确数学修正（如 2–3 步轻量迭代 Gauss-Newton/IRLS 取代静态 $\theta=0$ 单次展开）；
     5. 补全双路主模型查重（纳入 `CLAW` `arXiv:2609.12278` 并完成 `g36_verified`）。
   - **转为 `pivot` 的最小条件**：若 `True-Physics Dynamics Oracle` 提升 $< 12\%$（瓶颈在 $Q/\pi$），应转向测试时价值/规划联合适配（不再只修动力学）；若 `Oracle` 很高但仅被“物理状态空间 RLS + 冻结 `enc`”吃光（而纯动作仿射与欧氏潜空间 RLS 仍有大缺口），则应转向**像素/视觉输入或部分可观（POMDP）冻结世界模型**（状态空间 RLS 不可用之处）。

---

### 明确执行建议（有限纯基线判别方案，不代批实验）

建议**仅在严格遵守 DMControl 单套基准授权边界下，执行一次低成本、无新方法开发的纯无学习判别（`baseline_once`）**，待审批后方可上卡：

- **严格成本上限**：`<= 0.40 GPUh`（单卡 L40S 48G 或 4090 24G，严格 FP32 `allow_tf32=False`）且 `<= 1800s CPU`；**严禁触碰 Meta-World，严禁本轮编写或调参 `Fisher-RLS`**。
- **最小判别内容（两步合单）**：
  1. **Step 1（1–2 分钟体检，0 规划评估）**：实测核定官方 `nicklashansen/tdmpc2` 最小可用 `mt30`/`mt80` 权重规格（`model_size`、`latent_dim`、`simnorm_dim`、`horizon`、`LayerNorm` 位置与权重）、统计名义轨迹下 `SimNorm` 稀疏度分位数与 `l_{t+1}^{nom} - l_t^{enc}` 的组内 gauge 偏移，并测算严格 FP32 下单回合 MPPI 墙钟秒数（若单回合耗时导致预算超 `0.40 GPUh`，立即缩减至 2 个核心任务如 `walker-run` + `cheetah-run` × 独立 `probe_seeds` `n=10`，优先用批处理/向量化环境）。
  2. **Step 2（纯基线 + Oracle 摸底）**：在 DMControl 强非执行器偏移（如 $3\times/5\times$ 质量、高阻尼、高滑移摩擦）及无偏移 ID 护栏上，同卡同 seed（零 $t=0$ 泄密、五键一致）仅测：
     - 原版冻结 `TD-MPC2`（无适配）；
     - `True-Physics Dynamics Oracle`（冻结 $R,Q,\pi$ + 真物理一步步进 + 冻结 `enc` 重编码）；
     - 无学习 Veto-1 强基线：去先验/调方差 MPPI（`num_pi_trajs=0`）、动作空间闭式仿射校准、物理状态空间 10 行线性残差 RLS + 冻结 `enc` 重编码、欧氏潜空间岭回归 RLS（以及 3 行 logit EMA）。
- **硬性失败即停标准（任一触发即直接止损 `NV502-04`，绝不加码）**：
  1. 官方冻结 `TD-MPC2` 在强非执行器偏移下平均掉点 `< 15%`；
  2. `True-Physics Dynamics Oracle` 相对无适配平均提升 `< 12%`（证实瓶颈在冻结 $Q/\pi$）；
  3. 任一极简无学习基线（尤其物理状态空间 RLS + 冻结 `enc`、去先验 MPPI 或动作仿射校准）距 `True-Physics Dynamics Oracle` 缺口 `< 5%`；
  4. 实测官方 `SimNorm` 无明显稀疏尾部（Fisher-Rao 度量退化为欧氏常数倍）且欧氏潜空间 RLS 与 Oracle 缺口已很小；
  5. 严格 FP32 下单卡实际吞吐导致无法在合理成本内完成主实验（按实测外推全篇必破 `16 GPUh` 封顶）。

Decision: baseline_once
