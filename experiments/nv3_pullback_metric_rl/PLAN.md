# Next-Up 候选备胎设计书：`NV3-06 (PULLBACK-SAC)`

> **状态**：0-GPU 查重已完备（`verdict: YELLOW`，无 `RED` 1:1 撞车，`openreview_attribution_clean: true`，14 条 G36 强核验 hits，0 preflight errors）；暂存 scratch 目录不污染 `experiments/`（待 `NV3-05` 完赛交棒/止损或空卡就绪时正式建目录并 `ledger_cli.py register`）。

## 1. 核心科学问题与与 `NV3-05` 的严格正交性
- **`NV3-05 (EPI-PHYMIX)`** 攻克 **Buffer/Data-Side 病灶**：复发非平稳物理突变下，旧物理转移毒化 Off-Policy Bellman 目标。
- **`NV3-06 (PULLBACK-SAC)`** 攻克 **Action-Geometry/Optimization-Side 病灶**：在**无特权健康标签、无源域仿真器**的连续非平稳物理流中，一旦发生**非对称执行器退化/彻底失效 + 跨关节非对角传动耦合 + 状态依赖惯性/接触刚度跳变**，即使回放池完全干净（如滑动窗口），标准欧氏 Actor-Critic（SAC / CrossQ / SimbaV2 / AES）仍同时陷入两大几何崩溃：
  1. **动作梯度病态条件数爆炸（$\kappa(J_a)\gg 10$）**：高灵敏方向抖振摔倒、温和衰减方向推不动、彻底失效死关节无阻尼求逆爆炸；
  2. **欧氏动作熵错配探索**：各向同性动作熵 $\mathcal{H}(a|s)$（以及 ICML'26 AES 标量温度 $\alpha_t$）把探索方差均匀浪费在失效/打滑死关节与高危敏感关节上，无法按物理可控性将控制权威重分配至完好冗余关节。

## 2. 经双路审计数学纠偏后的统一闭式核心算子（零刷混沌熵、三区段符号 100% 自洽）
在短干净在线滚动窗口 $D_{\text{now}}$（$W=2048$）上维护轻量前向微动力学模型 $f_\psi(s, a) \approx \Delta s_{\text{norm}}$（用滚动增量方差白化 $\Delta s_{\text{norm}} = \Delta s / \text{std}(\Delta s)$，天然消除状态权重 $W$ 坐标依赖悖论！），取局部动作雅可比 $J_a(s) = \partial f_\psi / \partial a$ 构造**未阻尼物理拉回 Gram 矩阵**：
$$G(s) = J_a(s)^\top J_a(s) \in \mathbb{S}_+^{d_a}$$
由同一 $(G(s), \lambda)$ 闭式统一导出两项耦合算子：
1. **Tikhonov-LM 阻尼谱预条件自然动作梯度**：
   $$P_{\text{LM}}(s) = \big(G(s) + \lambda I\big)^{-1} G(s)^{1/2} \quad (\text{奇异值映射 } \psi(s_j) = \tfrac{s_j}{s_j^2 + \lambda})$$
   - 过敏感方向（$s_j \gg \sqrt{\lambda}$）：$\psi \approx 1/s_j$ 精准降步长抑抖振；
   - 温和退化/重负载方向（$s_j \sim \sqrt{\lambda}$）：$\psi$ 达峰补偿衰减；
   - 彻底断电/打滑死关节（$s_j \to 0$）：$\psi = s_j/\lambda \to 0$ 平滑归零，杜绝除以零爆炸！
   - 迹归一化（标称平稳态 $\bar{s}_j \approx 1$）保证 **G27 零漂移平稳无损**。
2. **高斯信道注水式可控物理推送熵（Water-Filling Pushforward Policy-Covariance Entropy）**：
   $$\mathcal{H}_{\text{push}}(\pi(\cdot|s); G(s)) = \frac{1}{2}\log\det\Big(\lambda I + G(s)\Sigma_\pi(s)\Big)$$
   - **关键防雷（彻底避开 CIP/F-CIP 刷混沌熵）**：该项**仅作用于当前步策略方差 $\Sigma_\pi(s)$ 的直接梯度（Actor 熵正则），绝不作为状态相关内禀奖励塞进 Bellman 目标**！
   - 对失效死关节（$g_j \to 0$），$\partial \mathcal{H}_{\text{push}}/\partial \sigma_j^2 = \frac{g_j}{2(\lambda+g_j\sigma_j^2)} \to 0$，探索方差自动停止浪费在死关节上，并“注水”重分配至高可控完好冗余关节！

## 3. 15 分钟 Stage-0a 3D 强基线缺口探针规格（严格遵循 Gate-0 + `≤2` 套公开 3D 基准）
- **主力 3D 基准（`≤2` 套）**：`Ant-v5`（8-DoF 冗余腿，经典非对称执行器退化 + 跨关节耦合）+ 跨套件 `MetaWorld` 或 `Humanoid-v5`（17-DoF 高冗余）；
- **核心非平稳物理工况（严打对角平庸解！）**：
  - Phase 1 标称 → Phase 2 **跨关节非对角旋转耦合（$B = R(\theta)\cdot\text{diag}(g)$）+ 严重非对称衰减（含 1-2 关节近零死区 $0.05\times$、部分关节高增益 $2.2\times$）+ 负载/摩擦突变**；
  - 另配 `G27` 纯平稳零漂移对照。
- **Stage-0a 仅测 4 臂（≤15-20m，使用与 `holdout_seeds` 互斥的 `probe_seeds=[11, 22]`，严格 `import tier1_harness`）**：
  1. `Oracle_CleanReset_KnownB`（上界，验证 `oracle_sr / return` 可解性）
  2. `SlidingWindow_LN_SAC`（干净短窗口标准欧氏 SAC，3-LR 独立调优）
  3. `AES_ScalarEntropy_ICML26`（ICML 2026 标量漂移熵调度钢人）
  4. `Diag_Pullback_Only`（对角缩放 Veto-1 消融，验非对角矩阵结构是否不可替代）
- **Stage-0b 验证净胜**：同 `probe_seeds` 加入 `Ours_Pullback_LM_PushEnt` + `Ours_NoPushEnt_Ablation`，必须同时净胜 `AES` 与 `Diag_Pullback_Only` `≥+5%`（且报告同卡真实 wall-clock 曲线与 G27 零退化）后，才进入 Tier-1 扩 5 Seeds 并送冷水初审！
