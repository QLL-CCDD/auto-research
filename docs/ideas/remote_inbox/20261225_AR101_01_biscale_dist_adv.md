# 远程 Idea 调研批次：`20261225_AR101_01_biscale_dist_adv`

- **提交时间**：`2026-12-25 17:20 CST`
- **战线与赛道**：`AR101` · RL Critic 几何、价值脱锚与缩放机理（`rl_critic_scaling`）
- **目标会议**：**`ICML 2027` Main Track**
- **聚焦方向**：`RL`（纯 Model-Free / Off-Policy Continuous Actor-Critic 价值学习底层机理，零 VLA/BC/SFT/Flow·Diffusion 动作头、零导航/地图、零灵巧手外设、零玩具 XML 主载体）
- **参考核心锚点论文**（注明分层）：
  1. `DAWN` (*What Makes Value Learning Efficient in Residual Reinforcement Learning?*, **ICML 2026 Spotlight**, `arXiv:2602.10539`, `openreview:tSMZHXtJwZ`)
  2. `FlashSAC` (*Fast and Stable Off-Policy RL for High-Dimensional Robot Control*, **RSS 2026**, `arXiv:2604.04539`) & `SimbaV2` (**ICML 2025 Spotlight**, `arXiv:2502.15280`, 仅作上游底座脉络) & `BRC` (**NeurIPS 2025**, `arXiv:2505.23150`)
  3. `DySEL` (*Learning the Supports for Categorical Critic in RL*, **arXiv 2026-07**, `arXiv:2607.01880`)
  4. `Revisiting Critic Estimation in Soft Actor-Critic Algorithms` (**arXiv 2026-11**, `arXiv:2611.05666`) & `FERPO` (**arXiv 2026-10**, `arXiv:2610.02198`)
  5. 上游经典理论锚：`Stop Regressing / HL-Gauss` (**ICML 2024**, `arXiv:2403.03950`)、`Continuous-Time Distributional Action Gaps` (Wiltzer et al., **NeurIPS 2024**, `arXiv:2410.11022`)、`Deep Advantage Updating / DAU` (Tallec et al., **ICML 2019**, `arXiv:1901.09732`)
- **已核查避坑墓碑**（经 `g2` 执行 `ledger_cli.py lessons --query "SAC"|"Critic"|"value"|"Replay"|"Residual"`）：
  - 彻底避开 `NV103-01`（ET-HLG：直接在原始 $Q$ 上做 symlog 导致高回报区分辨率退化与双侧 Jensen 校准失效——本案将 symlog-knot 锚定在零均值微尺度优势 $\hat{A}\approx 0$ 并使用 5 点 Gauss-Hermite **机器精度严格保均值投影**彻底消除 Jensen 偏差）；
  - 彻底避开 `NV1-33 / NV3-06 / NV3-09`（SAC 动作曲率/协方差/回拉探索）、`NV1-38`（TOPA-SAC）、`NV3-02`（CLIFF-MIX-HL）、`NV3-04`（STEIN-PG）、`NV1-28`（CS-TD）、`NV4-16`（JF-SC）及全部本地 15 个活题与同批 `AR102–AR106` 赛道边界。

---

## 候选 1（`AR101-01`）：双尺度分布优势 Critic（`BS-DAC` / Bi-Scale Distributional Advantage Critics）

- **题型与方向**：`方法创新` | `RL`（Off-Policy Distributional Critic 几何与缩放机理）
- **核心科学问题（1 句大白话）**：为什么现代缩放离线策略 RL 标配的单支撑分类/HL-Gauss 分布 Critic（`SimbaV2`、`FlashSAC`、`FastTD3`、`DySEL`）在长视野高折扣（$\gamma \to 1$）、高自由度控制或小幅残差控制下，无论怎么调全局回报缩放或动态边界，依然会出现**动作梯度 $\nabla_a Q$ 衰减与分辨力塌缩**——如何用无漂移、零 Jensen 偏差的双尺度分布 Bellman 分解从根源解除「宏观价值追踪」与「微观动作辨别」的不可兼得冲突？

### 一、上游工作谱系与独立漏洞解剖（严禁照抄作者 Limitation）
- **承接的上游 3 条脉络**：
  1. **分布分类 Critic 缩放线**：`Stop Regressing (HL-Gauss, 2403.03950)` → `SimbaV2 (2502.15280)` / `BRC (2505.23150)` / `FlashSAC (2604.04539)` → `DySEL (2607.01880)`，通过单支撑分类交叉熵 + 全局回报方差缩放或动态边界 $[v_{\min}, v_{\max}]$ 稳定深度 Critic 缩放。
  2. **优势更新与高频率动作间隔塌缩线**：`Advantage Updating` (Baird 1993) → `DAU` (`1901.09732`, 标量 MSE 下用 $(1-\gamma)^{-1}$ 缩放优势) → `Wiltzer et al.` (`2410.11022`, 连续时间 $h\to 0$ 分布退化与 superiority 理论) → `Revisiting SAC` (`2611.05666`, 实证发现标量 MSE `SAC-A/SAC-DA` 相对标准 Q-SAC **零提升**)。
  3. **动作梯度失效与残差缩放失配线**：`DAWN` (`2602.10539`, ICML 2026 Spotlight, 附录 D.2 实证 **C51 / QR-DQN / TQC 全部无法超越 MSE**) 与 `FERPO` (`2610.02198`, 指认回报训练 Critic 的 $\nabla_a Q$ 不可靠、转用 SNIS 前向 KL 但在高自由度 G1 人形上反输 REPPO)。
- **从实验表格 / 消融 / 数学结构中独立揪出的真裂缝**：
  1. **全局缩放不变性定理（粉碎“调全局缩放/动态边界即可解”的隐含假设）**：对任意策略 $\pi$，无量纲**动作优势-状态价值方差比**满足
     $$\rho_{\text{AV}} \triangleq \frac{\mathbb{E}_s\big[\operatorname{Var}_{a\sim\pi}(A^\pi(s,a))\big]}{\operatorname{Var}_s\big(V^\pi(s)\big)} = O\big((1-\gamma)^2\big)$$
     （在残差幅度 $\lambda$ 下进一步退化为 $O(\lambda^2(1-\gamma)^2)$）。**关键数学事实**：任何全局回报仿射缩放 $r \mapsto c \cdot r$（`SimbaV2`、`FlashSAC`、`PopArt`）或单支撑上下界优化 $[v_{\min}, v_{\max}]$（`DySEL` `2607.01880`）都会将 $V(s)$ 与 $A(s,a)$ 同比例缩放，**$\rho_{\text{AV}}$ 严格不变！**
  2. **单支撑 HL-Gauss 的“宏观追踪 vs 微观 Fisher 辨别”不可能三角**：在单支撑 $B$ 桶 HL-Gauss 分类 Critic 中，为了在 $V(s)$ 随训练跨 $O(\frac{1}{1-\gamma})$ 漂移时不发生零重叠交叉熵梯度崩溃，平滑带宽必须满足 $\sigma_{\text{bin}} = \Omega(\frac{R_{\max}}{B(1-\gamma)})$；但在同一状态下区分两个候选动作 $a_1, a_2$ 的目标分布 KL 散度与 Fisher 信息满足
     $$D_{\text{KL}}\big(\phi_{\text{HLG}}(Q(s,a_1)) \,\|\, \phi_{\text{HLG}}(Q(s,a_2))\big) \approx \frac{\big(A(s,a_1) - A(s,a_2)\big)^2}{2\sigma_{\text{bin}}^2} = O\big((1-\gamma)^2\big)$$
     同时，在 `SimbaV2` / `LayerNorm` / `FlashSAC` 的有界范数特征层中，占方差 $99\%$ 以上的状态价值 $V(s)$ 挤占归一化表征预算，导致 $\|\nabla_a Q\|$ 衰减与双 Critic 梯度余弦退化。
  3. **一理通解两桩 2026 悬案**：
     - 解释 **`DAWN` (ICML 2026, App. D.2)** 为何 C51/QR-DQN/TQC 全面败给 MSE（残差 $\Delta A$ 小于单个桶宽 $\Delta z$）；
     - 解释 **`Revisiting SAC` (`2611.05666`, Nov 2026)** 为何标量 MSE 优势/对偶 SAC (`SAC-A`/`SAC-DA`) 无提升——**MSE 的二阶曲率恒为常数 $1$，拆成 $V+A$ 不改变损失曲率**；唯有在**分布分类交叉熵**下拆分宏观 $V$ 支撑与微观 $\hat{A}$ 支撑，才能将动作优势的 Fisher 信息曲率放大 $(\sigma_V / \sigma_A)^2 = O((1-\gamma)^{-2}) \sim 100\times\text{–}1000\times$！
     - 解释 **`DreamerV3 / TD-MPC2` 原始 $Q$-symlog 的错位**：把 $\operatorname{symlog}$ 施加在原始 $Q$ 上会把最高分辨率浪费在无用的原点 $Q=0$，高回报区 $Q\sim 200$ 导数萎缩至 $\frac{1}{201}$；施加在**零均值状态中心化优势 $\hat{A}\approx 0$** 上则全训练全程把最高分辨率钉死在竞争动作区，同时用对数长尾无裁剪吸收跌崖负极端值！

### 二、核心机制（精确数学定义 · 零额外超参尺度混淆）
1. **双尺度网络与总内存严格对等**（3 在线 + 1 目标 = 4 网，与标准 Twin-Q SAC 的 2 在线 + 2 目标总网数相等；主对比额外配 **3-Critic 等参 Global-HLG** 严保 G8 公平）：
   - **宏观状态价值分布 Critic** $V_\psi(s)$ + 慢更新 EMA 目标 $V_{\bar\psi}(s)$（$\tau=0.005$）：在全局均匀 HL-Gauss 支撑 $z_k^V \in [v_{\min}, v_{\max}]$（$B=101$）上预测 $p_\psi^V(\cdot|s)$，$V_\psi(s)=\sum_k z_k^V p_{\psi,k}^V(s)$；
   - **双微观视野归一化优势分布 Critic** $\hat{A}_{\theta_1}(s,a), \hat{A}_{\theta_2}(s,a)$（**无需目标 $\hat{A}$ 网络**）：在**零中心 symlog 节点网格** $u_k \in [-u_{\max}, u_{\max}]$（默认 $u_{\max}=6.0, \tau_A=1.0, B=101$）、真实节点 $z_k^A = \tau_A \operatorname{symexp}(u_k) \in [-402.4, +402.4]$ 上预测 $p_{\theta_e}^A(\cdot|s,a)$，线性期望解码 $\hat{A}_{\theta_e}(s,a)=\sum_k z_k^A p_{\theta_e,k}^A(s,a)$，物理尺度优势 $A_{\theta_e}(s,a)=(1-\gamma)\hat{A}_{\theta_e}(s,a)$。
2. **机器精度严格保均值非均匀投影 $\Pi_{\text{symlog-HLG}}(y)$（彻底消灭 `NV103-01` Jensen 偏差）**：
   - 取 5 点 Gauss-Hermite 正交节点与权重 $\{(\xi_m^{\text{GH}}, w_m^{\text{GH}})\}_{m=1}^5$（对称满足 $\sum_m w_m^{\text{GH}}\xi_m^{\text{GH}}=0$），局部平滑宽 $\sigma(y)=0.75\,(z_{j+1}^A - z_j^A)$（其中 $z_j^A \le y \le z_{j+1}^A$），将每个正交点做精确重心 two-hot 投影后加权：
     $$q = \sum_{m=1}^5 w_m^{\text{GH}}\,\Pi_{\text{twohot}}\!\Big(\operatorname{clip}\!\big(y+\sigma(y)\xi_m^{\text{GH}},\, z_1^A,\, z_B^A\big)\Big) \implies \sum_{k=1}^B z_k^A q_k = y\;\text{（机器精度 } 10^{-7}\text{ 零 Jensen 偏差）}$$
3. **无漂移自洽软 Bellman 耦合更新**（对所有臂使用完全相同的回报缩放 $\bar{r}_t = r_t / \sigma_G$，SAC 原生 $\sigma_G=1$ 或 SimbaV2 共享 $\sigma_G$）：
   - **微观优势目标**（双头共享，无目标网络滞后失配）：
     $$\hat{y}_A = \frac{\bar{r} + \gamma (1 - d) V_{\bar\psi}(s') - V_{\bar\psi}(s)}{1 - \gamma}, \qquad \mathcal{L}_A(\theta_e) = D_{\text{KL}}\big(\Pi_{\text{symlog-HLG}}(\hat{y}_A) \,\|\, p_{\theta_e}^A(\cdot|s,a)\big)$$
   - **宏观价值目标**（$\tilde{a} \sim \pi_\phi(\cdot|s)$，不经梯度；TD3 去掉 $-\alpha\log\pi$ 并加目标平滑噪声）：
     $$y_V = V_{\bar\psi}(s) + (1-\gamma)\min_{e=1,2}\hat{A}_{\theta_e}(s,\tilde{a}) - \alpha\log\pi_\phi(\tilde{a}|s), \qquad \mathcal{L}_V(\psi) = D_{\text{KL}}\big(\Pi_{\text{HLG}}(y_V) \,\|\, p_\psi^V(\cdot|s)\big)$$
     不动点自动严格满足 $\mathbb{E}_{\pi}[A - \alpha\log\pi]=0$ 与 $V^\pi = \mathcal{T}^\pi V^\pi$，零显式中心化漂移，宏传播速度与标准 SAC-v2 精确一致。
   - **策略更新**（与标准 SAC 严格同物理量纲与同温度 $\alpha$ 标定，零额外 loss 权重超参）：
     $$\mathcal{L}_\pi(\phi) = \mathbb{E}_{s\sim\mathcal{D},\,\tilde{a}\sim\pi_\phi}\Big[\alpha\log\pi_\phi(\tilde{a}|s) - (1-\gamma)\min_{e=1,2}\hat{A}_{\theta_e}(s,\tilde{a})\Big]$$

---

### 三、最毒平凡基线（Veto-1）与精确 Stage-0a / Stage-0b 实验合同（供独立 GPU 实验窗直接执行）

> **全局硬铁律（执行窗必须逐项断言）**：
> - **数值精度**：严格 `torch.float32`，强制 `torch.backends.cuda.matmul.allow_tf32 = False` 与 `torch.backends.cudnn.allow_tf32 = False`（禁 bf16/fp16）；同实验全部对照臂必在同一物理 GPU 卡型上跑完。
> - **上卡前 10s 硬断言**：① `assert_zero_t0_leakage`（确认初态观测无任何 $t=0$ 泄密/物理穿透）；② `assert_arm_parity`（逐臂强校验 `action_dim / obs_dim / max_steps / action_limit / control_hz` 五键完全一致，严禁给任何基线减参数/锁步数/降频/换激活）；③ `assert_mean_preservation`（单测 $\max_y |\sum_k z_k^A \Pi_{\text{symlog-HLG}}(y)_k - y| < 10^{-5}$ 在 $[-350, +350]$ 全域成立）。
> - **种子严格隔离**：Stage-0a/0b 仅用 `probe_seeds = [101, 202]`；Tier-2 Confirm 留出 `holdout_seeds = [1001, 1002, 1003, 1004, 1005]`（零重叠防 G5）；每 checkpoint 在 30 条固定配对评测种子上确定性评测。

#### Stage-0a：极低成本解析显微镜探针（预计 `~0.15–0.30 GPUh` on Colab L4/T4 or 4090D）
- **载体**：精确解析连续状态-动作 **Infinite-Horizon Linear-Quadratic Regulator (LQR)**（$d_s=16, d_a=8$，可控稳定随机系统 $(A, B, Q_{\text{cost}}, R_{\text{cost}})$，通过离散代数 Riccati 方程精确算出闭式真值 $V^*(s) = -s^\top P s$、$Q^*(s,a)$ 与**解析真动作梯度** $\nabla_a Q^*(s, a) = -2(R + \gamma B^\top P B) a - 2\gamma B^\top P A s$），扫描 5 档折扣因子 $\gamma \in \{0.90, 0.95, 0.99, 0.995, 0.998\}$（同批离线+在线策略混合回放数据 $N=50{,}000$，统一 3 层 MLP-256 + LayerNorm + SiLU，Adam `lr=3e-4`, `batch=256`, 20k 梯度步，2 seeds `[101, 202]`）。
- **5 条同卡对照臂**：
  1. `Global-HLG-B101`（标准 `SimbaV2`/Farebrother 101 桶单支撑 HL-Gauss，共享返回方差缩放）；
  2. `Veto1a-HLG-B501`（**最毒平凡基线 1**：单支撑直接加到 501 桶并缩窄 $\sigma_{\text{bin}}$）；
  3. `DySEL-HLG`（单支撑动态学习 $[v_{\min}, v_{\max}]$，复现 `arXiv:2607.01880` 约束边界目标）；
  4. `Veto1b-Scalar-DAU`（**最毒平凡基线 2**：与 BS-DAC **完全相同**的 1-$V$ + 2-$\hat{A}$ 网络结构与 $(1-\gamma)^{-1}$ 目标，仅将交叉熵换为标量 MSE，复现 `DAU 1901.09732`）；
  5. `Ours-BS-DAC`（1-$V$ 宏观 HL-Gauss + 2-$\hat{A}$ 微观零中心 symlog-knot 保均值 HL-Gauss）。
- **必测指标**：① 真值动作梯度余弦 $\cos(\nabla_a \hat{Q}, \nabla_a Q^*)$（主机理轴）；② 动作梯度相对 L2 误差；③ 真实 $Q$-grounding MAE $|\hat{Q} - Q^*|$；④ 实测 $\rho_{\text{AV}}$ 与理论 $O((1-\gamma)^2)$ 斜率。
- **Stage-0a 明确通过 / 止损门槛**：
  - **通过（进入 Stage-0b）**：在 $\gamma \in \{0.995, 0.998\}$ 上，① `Global-HLG-B101` 出现清晰动作梯度余弦退化（相对 $\gamma=0.90$ 下降 $\ge 0.12$）；② `Ours-BS-DAC` 动作梯度余弦严格高于 `Global-HLG-B101`、`Veto1a-HLG-B501`、`DySEL-HLG` 及 `Veto1b-Scalar-DAU` **均 $\ge +0.08$**，且不发生 $V$ 价值发散。
  - **止损**：若 `Global-HLG-B101` 在 $\gamma=0.998$ 余弦已 $>0.95$（无余量），或 `Veto1a-HLG-B501` / `Veto1b-Scalar-DAU` 直接打平或反超 `Ours-BS-DAC`，立即停卡报总管！

#### Stage-0b：公开 3D 连续控制首版原型 + 2×2 析因（预计 `~2.0–3.5 GPUh` on Colab G4/L4 or 4090D）
- **主力公开基准（先单套件验余量，过关再扩 HumanoidBench）**：`DMControl Hard` 两个最具代表性的非饱和高自由度任务——**`humanoid-run`（$d_s=67, d_a=21$）**与 **`dog-trot`（$d_s=223, d_a=38$）**，每个任务测 **2 档折扣**：标准档 `gamma=0.99`（护栏+主分）与长视野高折扣档 `gamma=0.995`（正交压力阶梯，action_repeat=2, episode length=500 steps）。
- **底座与统一超参**（所有臂严格共享，严禁单独魔改）：
  - 骨干：`SAC + LayerNorm + Reward Variance Scaling`（`SimbaV2`-style 共享 running return std $\sigma_G$，hidden=512×2, LayerNorm, SiLU, `batch=256`, `UTD=2`, `lr_critic=lr_actor=3e-4`, `tau=0.005`, `buffer=500k`, `train_steps=300k` env steps = `600k` grad updates per run，auto-entropy `target_entropy=-d_a`，`probe_seeds=[101, 202]`）。
- **6 条严格公平对照臂（内嵌 2×2 析因 + 等参核查）**：
  1. `Global-HLG-2C`（标准 2-Critic 单支撑 101 桶 HL-Gauss SAC）；
  2. `Global-HLG-3C-ParamMatched`（**等参公平对照**：3 在线 Critic 匹配 `1V+2A` 总在线参数与反传算力，随机子集取 min）；
  3. `Veto1a-HLG-B501`（单支撑 501 桶高分辨率 HL-Gauss）；
  4. `DySEL-HLG`（单支撑动态边界 HL-Gauss，`arXiv:2607.01880`）；
  5. `Veto1b-Scalar-DAU-MSE`（**2×2 析因关键格**：完全相同 `1V+2A` 架构与 $(1-\gamma)^{-1}$ 目标的标量 MSE 版，直接回应 `2611.05666` 与 `DAU 1901.09732`）；
  6. `Ours-BS-DAC`（完整双尺度 Macro-$V$ + Micro-$\hat{A}$ 零中心保均值 symlog-knot HL-Gauss）。
  *(附最小消融 1 臂，可选同批或紧随：`BS-DAC-UniformMicro`，将 symlog 节点换为均匀微支撑 $[-5, 5]$，专验 symlog 长尾对跌崖负回报的必要性。)*
- **主轴与正交内部探针指标（每 25k env steps 记录）**：
  - **主轴**：30-episode 确定性评测 Episodic Return（均值 + 种子明细）与 AUC；
  - **正交内部机理轴（必录，防黑箱调参）**：
    1. 实测 $\rho_{\text{AV}} = \operatorname{Var}(A)/\operatorname{Var}(V)$ 与支撑宽比 $\sigma_V/\sigma_A$；
    2. 双 Critic 动作梯度余弦 $\cos(\nabla_a Q_1, \nabla_a Q_2)$ 与动作敏感度 $\|\nabla_a Q\|_2$；
    3. 蒙特卡洛真实回报 Q-Grounding MAE $|Q(s_0, a_0) - G_0^{\text{MC}}|$；
    4. 训练墙钟吞吐（steps/sec，护栏 $\le 1.25\times$ `Global-HLG-2C`）。
- **Stage-0b 明确通过 / 止损门槛**：
  - **通过（移交 Tier-2 扩展至 6 任务 DMControl Hard + 4 任务 HumanoidBench × 5 holdout seeds + SimbaV2/TD3 双底座）**：
    1. 在 `gamma=0.995` 压力档上，`Ours-BS-DAC` 相对全部 5 个基线（含 `Global-HLG-3C-ParamMatched`、`Veto1a-HLG-B501`、`DySEL-HLG`、`Veto1b-Scalar-DAU-MSE`）均取得 **$\ge +6\%$（目标 $\ge +15\%$）平均归一化回报净增益**，且 2/2 种子方向一致；
    2. 在 `gamma=0.99` 标准档上零退化（最差任务相对 `Global-HLG-2C` $\ge -3\%$）且整体持平或更优；
    3. 内部探针证实双 Critic 动作梯度余弦或 MC Grounding 误差至少一项呈清晰正向分化，墙钟开销 $\le 1.25\times$。
  - **止损**：若 `Ours-BS-DAC` 在 `gamma=0.995` 上未跑赢 `Veto1b-Scalar-DAU-MSE` 或 `Global-HLG-3C-ParamMatched` 达 `+6%`，或 `BS-DAC` 出现价值发散/坍塌且一次结构诊断（如检查 $y_V$ 中 $\tilde{a}$ 多样本数 $M=1\to 4$ 或 $\tau_A$ 标定）后仍无起色，果断止损切换 `AR101-02`。

---

### 四、拟规划正文 3–5 个核心图表槽位（ICML 2027 8 页紧凑结构）
1. **Fig.1（机理显微镜/定调）**：左放解析 LQR 上 $\gamma\in[0.90, 0.998]$ 动作梯度余弦剪刀差曲线（单支撑 HL-Gauss / B=501 / DySEL 崩塌 vs BS-DAC 恒稳）；右放 Macro-$V$ + Micro-$\hat{A}$ 零中心 symlog-knot 保均值投影与自洽 Bellman 耦合流图。
2. **Fig.2 / Table 1（主基准 + 全部强基线/平凡基线）**：`DMControl Hard`（6 难题）+ `HumanoidBench`（4 高维 61-DoF 任务）在 `SAC` 与 `SimbaV2` 双底座上的 5-seed IQM 对比主榜（对阵 `Global-HLG-2C/3C`、`B=501`、`DySEL`、`Scalar-DAU`、`MSE-SAC`）。
3. **Fig.3（内部机理直接探针）**：训练全程追踪 ① $\rho_{\text{AV}}$ 与 $\sigma_V/\sigma_A$；② 双 Critic 动作梯度余弦 $\cos(\nabla_a Q_1, \nabla_a Q_2)$ 与敏感度 $\|\nabla_a Q\|$；③ 蒙特卡洛 Q-Grounding Error 与局部动作排序准确率。
4. **Fig.4（第二正交轴与难度缩放阶梯）**：双压力阶梯——① 折扣视野阶梯 $\gamma\in\{0.95, 0.99, 0.995, 0.997\}$；② 残差控制小动作幅度阶梯 $\lambda\in\{1.0, 0.2, 0.05\}$（直接呼应并解释 `DAWN` App. D.2 现象）。
5. **Fig.5 / Table 2（代表任务 2×2 析因消融 + TD3 跨算法泛化）**：仅在 `humanoid-run` 与 `dog-trot` 做干净 2×2 析因（`{Monolithic Q, Decoupled V+A} × {MSE, Bi-Scale Symlog-HLG}`）、symlog 节点 vs 均匀微支撑消融、以及 `TD3` 底座即插即用验证。

---

### 五、双路去壳查重总结与差异边界（详见同目录 `novelty_audit_log.json`）
- **综合裁决**：**`YELLOW`**（`independent_retriever_a`: `GREEN`；`independent_retriever_b`: `YELLOW`；并集 19 条查询覆盖 `Q1–Q5`，`openreview_attribution_clean: true`，`ICML search-peers top-10 mean_sim = 0.182 >= 0.15`；2026-12 `arXiv:2612.*` 按规豁免不引不干扰）。
- **最接近的 2–3 篇前置文献差异边界**：
  1. **Deep Advantage Updating (`DAU`, ICML 2019, `arXiv:1901.09732`) & `Revisiting SAC` (`arXiv:2611.05666`, 2026-11)**：前者在标量 MSE 中提出 $(1-\gamma)^{-1}$ 优势更新，后者实证标量 MSE 软优势/对偶 SAC 相对标准 Q-SAC **无增益**；`BS-DAC` 明确承认标量优势更新的代数渊源，将核心贡献精准钉在**单支撑分布分类 Critic 的 $O((1-\gamma)^2)$ 全局缩放不变 Fisher 分辨率塌缩定理 + 零中心保均值 symlog-knot 双尺度分布 Critic**，并以 `Scalar DAU-SAC` 作为 2×2 析因必测基线证明增益专属于分布分辨率解耦。
  2. **Continuous-Time Distributional Action Gaps (Wiltzer et al., NeurIPS 2024, `arXiv:2410.11022`) & `DySEL` (`arXiv:2607.01880`, 2026-07)**：Wiltzer 等人在连续时间 $h\to 0$ 提出概率 superiority 理论（仅在离散期权交易验证）；`DySEL` 动态学单支撑 HL-Gauss 上下界 $[v_{\min}, v_{\max}]$。`BS-DAC` 证明单支撑动态边界对 $\rho_{\text{AV}}=O((1-\gamma)^2)$ 严格不变，并首次在连续控制 Actor-Critic（SAC/TD3/SimbaV2）中实现零目标网络滞后、零 Jensen 偏差的双尺度分类优势 Critic。

---

### 六、候选 2（`AR101-02`）下一波接续方向（一句话预告）
- **`AR101-02`（Router-Consistent / Anti-Exploitation MoE Critics for Actor-Critic Scaling）**：针对 `ScaleMoE`（ICML 2026 Spotlight）在稀疏 MoE Critic 中暴露的 **$K=1$ 塌缩、输出级门控在单任务 DMC 输给特征级门控、以及 $\nabla_a Q_{\text{MoE}} = \sum g_i \nabla_a Q_i + \operatorname{Cov}_g(Q_i, \nabla_a \text{logit}_i)$ 引发的伪路由劫持梯度与 Bellman 自举路由抖动（Routing Churn）**，研究状态-动作路由解耦与跨目标路由一致性约束。

---

## 横向比较与推荐排序

| 排序 | 候选编号 | 核心科学问题 | 方向与题型 | 立足点验证成本 | 最大风险点 | 推荐结论 |
|---|---|---|---|---|---|---|
| 1 | `AR101-01` (`BS-DAC`) | 单支撑分布 Critic 在 $\gamma\to 1$ / 微幅控制下的 $O((1-\gamma)^2)$ 全局缩放不变 Fisher 分辨率塌缩与双尺度保均值 symlog-knot 分布优势分解 | `RL` · 方法创新 | Stage-0a `~0.2 GPUh` + Stage-0b `~2.5–3.5 GPUh`（Colab G4/L4/4090D） | 需以 2×2 析因硬证超越 `Scalar DAU-SAC` 与 `B=501 / DySEL` | **优先验证（立项提交）** |
| 2 | `AR101-02` (`RC-MoE-AC`) | 稀疏 MoE Critic（`ScaleMoE`）中的伪路由劫持梯度 $\operatorname{Cov}_g(Q_i,\nabla_a\text{logit}_i)$ 与 Bellman 自举路由抖动 | `RL` · 方法创新 | Stage-0a `~0.5 GPUh` + Stage-0b `~3.0 GPUh` | 需证明超出单一 `ScaleMoE` 架构且不可被 1 行 state-only router 打平 | 备选（第 2 波续挖） |
