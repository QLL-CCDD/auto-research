> 📌 **[历史过程文档声明 (2026-12-12)]**：本文件为早期探索/规划过程稿；全仓所有 35 题实时权威结论请一律以唯一事实源 [`docs/ideas/master_idea_ledger.json`](../ideas/master_idea_ledger.json) 与 [`docs/MASTER_IDEA_LEDGER.md`](../MASTER_IDEA_LEDGER.md) 为准。

# 高潜力未解问题选题池（面向 RSS / CoRL / ICLR & AI 审稿高分）

> **筛选标准**：
> 1. **未解决（Unresolved）**：已做 2025–2026 顶会查新排雷，核心现象与机制尚未被现有论文解决；
> 2. **陌生但有理（Unfamiliar-yet-True）**：审稿人第一眼觉得视角新鲜，第二眼被数学/物理直觉彻底折服；
> 3. **AI 审稿高分体格**：具备清晰的闭环数学分解、强反直觉现象、极简无 hack 干预、公平基线和明确消融路径；
> 4. **快验证**：能立即在现有单卡 GPU（`4090-A` 等）上通过先导小实验（Pilot）快速验证或证伪。

---

## 综合打分总览（满分 30 分）

| 排名 | 编号与题眼 | 陌生感/新意 | 问题合理性 | AI审稿友好度 | Pilot速度 | 上限潜力 | 方法简洁度 | 总分 | 优先级 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **Idea 01：流形法向恢复力盲区** — 离线 MSE/RACE 失效的动力学根因、零仿真闭环稳定性审计与跨轨迹差分恢复正则 | 5 | 5 | 5 | 5 | 5 | 5 | **30** | **🔥 立刻 Pilot** |
| **2** | **Idea 02：潜噪声雅可比的瓶颈零空间坍缩** — 揭穿 Flow/Diffusion 策略在 Best-of-N 测试时缩放与潜空间 RL (DSRL) 中的接触瓶颈天花板 | 5 | 5 | 5 | 5 | 5 | 4 | **29** | **🔥 立刻 Pilot** |
| **3** | **Idea 03：离散-连续频谱刚性失步** — Flow Matching 少步推理下夹爪二值跳变奇点对连续位姿的相移与梯度劫持 | 4 | 5 | 4 | 5 | 4 | 5 | **27** | 备选二梯队 |
| **4** | **Idea 04：物理不可逆悬崖与等权 BC 偏置** — 轨迹上非对称吸收失败态导致的策略风险中性崩溃与不可逆加权模仿 | 5 | 4 | 4 | 4 | 4 | 4 | **25** | 备选二梯队 |
| **5** | **Idea 05：动作分块-低层阻抗共振相变** — 控制器刚度与负载变化如何诱发开环 Chunk 的动态滞后与接触力失稳 | 4 | 4 | 4 | 4 | 4 | 4 | **24** | 备选二梯队 |
| **6** | **Idea 06：多任务 VLA 混合的“隐性相位干涉”** — 相似视觉前缀对应分叉接触目标时的特征梯度对消与离线干涉预测 | 4 | 4 | 3 | 3 | 4 | 3 | **21** | 暂缓观察 |

---

## 🔥 重点方向 1（Idea 01）：流形法向恢复力盲区（The Transverse Restoring Blindspot）

### 1.1 一句话切口
> **为什么验证集 Action MSE 更低、甚至平滑正则更强的模仿/流匹配策略，闭环成功率反而暴跌？因为现有全部离线指标都在测量“专家轨迹上的点误差 $b_t$”，而决定闭环不崩的是“偏离轨迹后的法向恢复反馈 $\partial \pi/\partial s$”。仅用离线专家数据中天然存在的跨轨迹汇聚对，就能零仿真精准预测闭环成功率，并用 5 行差分恢复正则治愈崩盘。**

### 1.2 核心机理与数学分解（AI 审稿人极爱）
对于闭环动力学 $s_{t+1} = f(s_t, \pi_\theta(s_t))$，在专家轨迹 $s_t^*$ 附近做一阶扰动展开（$e_t = s_t - s_t^*$）：
$$e_{t+1} \approx \underbrace{\left(\frac{\partial f}{\partial s} + \frac{\partial f}{\partial a}\frac{\partial \pi_\theta}{\partial s}\right)}_{\text{闭环误差放大矩阵 } M_\theta(s_t^*)} e_t + \underbrace{\frac{\partial f}{\partial a}\big(\pi_\theta(s_t^*) - a_t^*\big)}_{\text{On-Manifold 偏置 } b_t}$$
- **现有工作的盲区**：
  - `Validation Loss / Action MSE` 和 2025/2026 最新的 `RACE` 都**只测了第二项 $b_t$**；
  - 传统 `Jacobian Frobenius Norm Regularization`（压小 $\|\nabla_s \pi\|_F$）走向了另一个极端：**无差别压平梯度反而杀死了正确的法向负反馈（把策略压成盲目开环复读机）**！
- **零仿真读取真实法向恢复方向（核心巧妙之处）**：
  - 专家演示集 $\mathcal{D}$ 中，不同轨迹在靠近关键瓶颈/子目标时会自然汇聚（funneling）。取两条不同专家轨上空间邻近但有横向偏移的状态对 $(s_i, s_j)$（满足 $\|s_j - s_i\| \le r$ 且 $k$ 步后距离缩小 $\|s_{j+k}-s_{i+k}\| < \gamma \|s_j - s_i\|$），专家动作差分 $\Delta a^* = a_j^* - a_i^*$ 隐含了**无需仿真器即可观测的真实物理恢复反馈**！
  - 据此定义纯离线诊断指标 **Transverse Restoring Score (TRS)**：衡量策略响应差分 $\Delta \hat{a}_\theta = \pi_\theta(s_j) - \pi_\theta(s_i)$ 与真实恢复差分 $\Delta a^*$ 的方向对齐（余弦/投影）与相对幅值误差（特别是“反向发散 / 零响应盲化率”）。
- **极简干预（5 行代码，零仿真、零新数据）**：
  - **Cross-Trajectory Restoring Consistency (CTRC)**：在标准 BC / Flow Matching 损失上叠加汇聚邻域状态对的差分恢复一致性项：
    $$\mathcal{L}_{\text{CTRC}} = \mathcal{L}_{\text{BC}} + \lambda \cdot \mathbb{E}_{(i,j)\in\mathcal{P}_{\text{conv}}}\Big[\big\|(\pi_\theta(s_j) - \pi_\theta(s_i)) - (a_j^* - a_i^*)\big\|^2\Big]$$

### 1.3 可证伪先导实验假设（Pilot 门禁）
- **H1（离线选模高于）**：在同一任务的跨训练周期、跨正则化、跨架构（MLP-BC / Residual-MLP / Chunked-MLP / Flow Matching）checkpoint 池中，**TRS** 与真实闭环成功率的 Spearman $\rho$ 显著高于 Validation MSE、RACE-style 累积误差及无符号 Jacobian Norm（目标 $\Delta\rho \ge +0.25$）。
- **H2（反直觉相变：过拟合与捷径的“法向盲化”）**：随着过拟合加深或加入强相关本体感知/时间特征（Shortcut），Validation MSE 持续下降，但 TRS 显著退化，精确预警闭环掉点；同时盲目加大普通 Jacobian 范数惩罚会同时拉低 TRS 与闭环成功率。
- **H3（极简干预见效）**：仅加 5 行 **CTRC** 损失（不增数据、不碰仿真器），在带初始扰动与执行噪声的闭环评测中显著提升成功率（目标绝对提升 $\ge +15\%$）。

---

## 🔥 重点方向 2（Idea 02）：生成式策略潜噪声雅可比的「瓶颈零空间坍缩」（Bottleneck Null-Space Collapse）

### 2.1 一句话切口
> **CoRL 2025 两大爆火范式——潜空间 RL 微调（DSRL）与测试时噪声采样缩放（RoboMonkey Best-of-N）——都默认改变预训练 Flow/Diffusion 策略的输入高斯噪声 $z$ 就能在动作空间自由探索。我们发现一个被完全忽视的几何天花板：在任务最容易失败的精细接触瓶颈处，映射 $G_\theta(z; s)$ 的雅可比 $J_z G_\theta$ 发生剧烈的“相位依赖各向异性坍缩”，关键横向纠偏方向落入零空间，导致采再多样本也原地打转、潜空间 RL 必须推向 OOD 极端长尾才能动弹！**

### 2.2 核心机理与数学刻画
设预训练 Flow Matching / Diffusion Policy 将潜噪声 $z \sim \mathcal{N}(0, I_d)$ 通过 $K$ 步 ODE 映射为动作 $a = G_\theta(z; s) \in \mathbb{R}^{d_a}$。对其在当前状态 $s$ 处求潜-动雅可比 $J_z(s) = \frac{\partial G_\theta(z; s)}{\partial z}$ 并做奇异值分解 $J_z(s) = U \Sigma V^\top$：
1. **相位依赖有效秩坍缩（Phase-Dependent Effective Rank Collapse）**：
   - 自由空间 / 多模态分叉点：演示分布宽，$J_z(s)$ 有效秩高、最小奇异值 $\sigma_{\min}$ 较大；
   - **狭窄接触 / 对准瓶颈点**：专家轨迹高度汇聚，条件分布 $p(a|s)$ 退化为极窄峰，导致整个 $d$ 维潜空间被极度压缩——**有效可控半径 $\sigma_i(s)$ 暴跌 1–2 个数量级**！
2. **各向异性方向错位（Tangential vs. Transverse Controllability Mismatch）**：
   - 残存的最大奇异向量 $u_1$ 往往沿着演示速度变化最大的**轨迹切向（快/慢）**，而决定成败的**横向对准/避碰法向 $n_\perp$** 上的可控能 $\|n_\perp^\top J_z(s)\|_2$ 趋近于 0（落在近零空间）！
3. **高于后果**：
   - **Best-of-N Test-Time Scaling 失效**：即使有完美 Oracle Verifier，从 $\mathcal{N}(0, I)$ 采 $N=1\to 512$ 个样本，沿瓶颈纠偏方向的最大动作偏移也够不到成功域；
   - **Latent RL (DSRL) 范数爆炸**：为了产生 $\delta a_\perp$ 的修正，潜向量必须偏离到 $\|z^*\| \gtrsim \|\delta a_\perp\| / \sigma_\perp(s) \gg \sqrt{d}$，脱离预训练高斯支撑域导致动作失控！
4. **极简解法：Null-Space Complementary Steering (NSCS)**：
   - 不粗暴替代 DSRL，而是在瓶颈处利用可在线低成本估计的局部样本协方差 $\Sigma_a(s) = \text{Cov}_{z}[G_\theta(z; s)]$ 自动识别“低方差零空间子空间 $P_\perp(s)$”，**仅在预训练流场无法覆盖的近零空间方向上释放轻量动作残差/温度注入**，在自由空间保持纯潜空间 steering 以保留多模态先验！

### 2.3 可证伪先导实验假设（Pilot 门禁）
- **H1（瓶颈秩坍缩与方向错位现象）**：在带“多模态绕障 + 狭窄插孔/对接瓶颈”的连续操作环境（以及真实 6-DoF 机械臂演示轨迹）上训练标准 Flow Matching Policy，实测瓶颈相位的 $J_z$ 有效可控半径和横向纠偏可控能比自由空间骤降 **≥5×–10×**。
- **H2（Best-of-N 与 Latent Steering 天花板）**：当在瓶颈处施加微小几何偏移（sim-to-real / 标定偏差）时，即使给 Vanilla Best-of-N（$N$ 增至 512）和标准 Latent Steering（限制 $\|z\| \le R$）配上 **Oracle 评价器**，成功率仍被锁死在低天花板；若放开 $\|z\|$ 范数，动作立刻 OOD 崩坏。
- **H3（Null-Space Complementary Steering 破局）**：自动检测低方差零空间方向并在该互补子空间做极小幅残差修正，在**相同总动作扰动预算**下大幅突破纯潜空间 steering 天花板（目标绝对提升 $\ge +25\%$），同时在自由空间完整保留原有流场多模态结构。

---

## 备选二梯队方向简述（留作后续拓展）

- **Idea 03（离散-连续频谱刚性失步）**：分析 Flow Matching 中连续位姿与二值夹爪共享同一 ODE 时间表时，在 1–4 NFE 下夹爪翻转瞬间因条件速度场奇点产生的 1–4 步相位滞后（Gripper-Pose Phase Lag），验证分频/解耦时间表修复效果。
- **Idea 04（物理不可逆悬崖与等权 BC）**：量化不同状态在微扰下的“恢复概率骤降斜率（Irreversibility Cliff）”，揭示等权 BC 为什么在可逆自由空间浪费容量、在不可逆悬崖边缘缺乏单边安全裕度。
- **Idea 05（动作分块-低层阻抗共振相变）**：研究同一预训练 Action Chunk 策略在不同低层 PD 刚度/外力负载下出现动态跟踪相位滞后与接触力振荡的相图。
- **Idea 06（多任务 VLA 混合的隐性相位干涉）**：分析多任务示范库中具有相似视觉前期状态但不同接触目标时的梯度冲突与负迁移预警。
