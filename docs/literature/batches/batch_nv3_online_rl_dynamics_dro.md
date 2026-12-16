# BATCH-NV3 专项调研与四步淘汰报告：去 VLA / 去 BC / 去扩散流场 · 具身连续控制在线 RL 训练动力学、课程重置与跨物理鲁棒优化

> **批次编号**：`BATCH-NV3`（赛道专属代号 `TRACK_ID = NV3`，严格物理隔离 `nv3_` 前缀）  
> **调研时间**：`2026-12-13 CST`  
> **目标顶会**：`ICML 2027 Main Track` & `RSS 2027`  
> **赛道红线**：**零 VLA、零纯 BC、零 Diffusion/Flow 去噪采样、禁用 `RoboDojo`**；避开本仓 `W2-07` 与 `W2-14`；算力仅用 `l40s-1`（NVIDIA L40S 48GB，224 核 CPU，严格 `torch.float32` 且 `allow_tf32=False`）。  
> **查重覆盖**：两路互不共享上下文独立检索子代理（`Retriever-A` 19 条去壳查询 + `Retriever-B` 35 条深度去壳查询 = **54 条纯 RL 算子查询**）∪ `P-Accept` 内置顶会真录用目录横扫（`ICML 2026` 6,341 篇 + `ICLR 2026` 5,351 篇 + `RSS 2026` 210 篇 = **11,902 篇真录用论文**）+ OpenAlex/arXiv 元数据核实。

---

## 一、🧊 冷水四问预填表（当轮唯一胜出 Top-1：`NV3-01 · PAIR-CHI2-RESET`，v4.0 强制置顶）

> **说明**：本表为 0-GPU 调研与 Tier-1 上卡前的**预注册硬指标与诚实边界声明**（零提前正向结果宣称；上卡完赛后将逐项替换为真实 3D 实测数字）。

| 冷水四问 | 预注册基线口径与诚实边界（严禁虚高与致残基线） |
|---|---|
| **Q1. 满配真基线净增益是多少？** | **尚未上卡实测（0 提前宣称）**。Tier-1 将在 `MetaWorld-v3` 公开 3D 接触操控（`peg-insert-side-v3` / `assembly-v3`）上，先对现代强基座 **SimBa-LayerNorm + WeightDecay SAC（严格 FP32, `allow_tf32=False`, `.sum()` logprob）** 在 `Uniform-Reset` 下做 **3 档独立 LR 扫描**（`{1e-4, 3e-4, 1e-3}`），锁最优 LR 后同场公平对比 5 臂：① `Uniform (OmniReset-style)`；② `SFL p(1-p)` (NeurIPS 2024)；③ `PLR |TD-error|` (ICML 2021)；④ `SFL + RevChi2`（无成对解耦消融）；⑤ **`Ours (PAIR-CHI2-RESET)`**。预注册过关门槛：相对 $\max(\text{Uniform}, \text{SFL}, \text{PLR}, \text{SFL+RevChi2})$ 取得 **`+6 ~ +15 pp`** 稳健显著净增益（触发 `>= +20 pp` 即挂起 `EXPLOSIVE_GAIN_HOLD` 跑 7 步法医排雷）。 |
| **Q2. 榜单余量与单骨干拆解在哪？** | 目标基准处于 **`25%–75%` 黄金分辨区**（`MetaWorld-v3` 紧接触任务在 150k–250k 步预算与稀疏/半稀疏接触阶段下 `Uniform-SAC` 落于 `30%–65%` 区间，严禁使用 `>=85%` 饱和任务充当突破主证据）；独立报告两类场景（**场景 A：纯原生无加噪 3D 任务**；**场景 B：含物理接触滑脱微扰 3D 任务**）各自的 `n / W-L / Holm-p / 95% 聚类 Bootstrap CI` 与 3-Seed 曲线。 |
| **Q3. 在哪里不成立 / 失效边界？** | **预先声明三项明确失效边界**：① 若任务所有初始状态难度完全齐次且无显著接触偶然噪声（零效应区），`PAIR-CHI2-RESET` 经 G27 正则对偶自然退化回 `Uniform`，此时预期增益约 `0 pp`（非劣效护栏）；② 若任务在 `Uniform` 下已于极短步数内达到 `>90%` 饱和（如简单 `reach-v3`），重置课程无增益空间；③ 同重置态 CRN 成对采样要求并行仿真器支持对同一重置态复现相同外扰种子（真机无重置条件下仅适用于 Sim-to-Real 仿真训练阶段，不宣称真机在线重置）。 |
| **Q4. 最小切片样本量够不够？** | Tier-1 锁定 **固定重置池 $M=64$ 唯一初始状态**（打印每 seed `len(set(init_state_idx)) == 64` 杜绝伪重复），评估集为**严格留出且全覆盖目标分布 $\mu_0$ 的 `n=64` 唯一状态 × 3 seeds = `192` 独立评估轨迹/臂**（单 seed 切片 `n=64 >= 50`），且全程记录 `IS_second_moment E[w^2]` 与已学状态最小覆盖率 `min(mu/mu0)`。 |

---

## 二、2024–2026 前沿精选文献核验总表（共 18 篇，覆盖强 RL 基座、塑性、重置课程与 DRO-RL）

| 编号 | 会议 / 年份 | 论文标题与核验标识 | 核心机理 / 数学算子 | 对 `BATCH-NV3` 的直接价值或撞车警示 |
|---|---|---|---|---|
| **NV3-LIT-01** | **RSS 2026** | **FlashSAC**: Fast and Stable Off-Policy Reinforcement Learning for High-Dimensional Robot Control (`arXiv:2604.04539` / `doi:10.15607/rss.2026.xxii.099`) | 显式约束权重/特征/梯度范数 + 降更新频次 + 大并发仿真缓冲，高维 Off-Policy SAC 分钟级收敛 | 现代强 RL 基座锚点；证明单纯范数归一化在通用连续控制已饱和，禁止再做普通 SN/LN 换皮 |
| **NV3-LIT-02** | **ICML 2025** *(Spotlight)* | **SimBaV2**: Hyperspherical Normalization for Scalable Deep Reinforcement Learning (`arXiv:2502.15280`) | 超球面归一化 + HL-Gauss 分布式 Critic + 回报缩放，解决深度 RL 扩容坍缩 | 必须作为本赛道现代强基线骨干核心组件（LN/超球面归一化 + WD） |
| **NV3-LIT-03** | **arXiv 2025** | **FastTD3**: Simple, Fast, and Capable Reinforcement Learning for Humanoid Control (`arXiv:2505.22642`) | 大批 GPU 并行仿真 + HL-Gauss 分布式 Critic + 极简 TD3，15 分钟 Sim-to-Real | 揭示固定带宽标量均值 HL-Gauss 是当下高吞吐 RL 标配，为 `NV3-02` 提供精确靶点 |
| **NV3-LIT-04** | **NeurIPS 2024** | **BRO**: Bigger, Regularized, Optimistic (`arXiv:2405.16158`) | BroNet 强正则（LayerNorm+WD）+ 周期重置 + 乐观探索 | 证实单纯“大网络+正则+重置”已被完整占据（斩杀 `NV3-C01`） |
| **NV3-LIT-05** | **ICLR 2026** | **Sample Weight Decay (SWD)**: The Rank and Gradient Lost in Non-stationarity (`OpenReview:5DpzzTPnJZ`) | 证明非平稳 TD 下梯度呈 $\Theta(1/k)$ 衰减与特征秩坍缩，提出样本权重衰减 | 正面围剿 `NV3-C01`，确认通用塑性丧失正则极度拥挤 |
| **NV3-LIT-06** | **ICML 2026** | **SPHERE** (`OpenReview:hXyv6xeHkO`) & **Spectral Collapse Drives Loss of Plasticity** (`OpenReview:O6rHSkpYJU`) | 频谱坍缩驱动塑性丧失与 MoE 谱塑性维持 | 与 `NV3-C01` 高重叠，确认谱正则防塑性路线已红海 |
| **NV3-LIT-07** | **ICML 2024** | **Stop Regressing**: Training Value Functions via Classification for Scalable Deep RL (`arXiv:2403.03950`) | HL-Gauss 分类交叉熵替代 MSE 回归拟合价值函数 | 分布式 Critic 理论母体；`NV3-02` 需在其精确支集下解剖双峰悬崖涂抹 |
| **NV3-LIT-08** | **RLC / RLJ 2026** | **DySEL**: Learning the Supports for Categorical Critic in Reinforcement Learning (`arXiv:2607.01880`) | 拉格朗日极小极大动态学习分类 Critic 支集端点 $[v_{\min}, v_{\max}]$，收紧 MSBE 上界 | 占据“全局动态支撑/尺度 HL-Gauss”，迫使 `NV3-02` 避开支集缩放转向多样本非均值混合投影 |
| **NV3-LIT-09** | **NeurIPS 2026** | **TARL**: Target-Aligned Reinforcement Learning (`arXiv:2603.29501`) | 剖析 target network 稳定性-时效性权衡，按 online-target 对齐度样本级加权去滞后 | 与 `iS-QL (ICLR 2026, 2506.04398)`、`CrossQ`、`AdaQN (2405.16195)` 四面合围斩杀 `NV3-C03` |
| **NV3-LIT-10** | **ICLR 2026** | **OmniReset**: Emergent Dexterity via Diverse Resets and Large-Scale RL | 程序化海量均匀重置分布直接涌现长程灵巧接触操作，零示范零手工课程 | `NV3-01` 最硬核实证对照基线（`Uniform-Reset`）；揭示静态均匀重置在异质难度池中浪费大量算力 |
| **NV3-LIT-11** | **NeurIPS 2024** | **SFL (Sampling for Learnability)**: Investigating and Improving Regret Approximations for Curriculum Discovery | 以二值成功率可学习性 $p(1-p)$ 替代高噪遗憾近似，大幅超越 PLR/ACCEL | `NV3-01` 第一理论靶点与必配强基线：证明其 $p(1-p)$ 在不可控 50/50 接触 Noisy-TV 悬崖恰取全局极大值 `0.25` 导致锁死！ |
| **NV3-LIT-12** | **ICLR 2026** | **TRACED**: Transition-aware Regret Approximation with Co-learnability for Environment Design (`arXiv:2506.19997`) | 转移预测误差 + 共可学习性改进 UED 遗憾近似 | 斩杀 `NV3-C04`；与 `PACE (ICML 2026)`、`SCOUT (NeurIPS 2026)` 构成重置课程现代竞品群 |
| **NV3-LIT-13** | **ICLR 2026** | **LPM**: Beyond Noisy-TVs: Noise-Robust Exploration via Learning Progress Monitoring | 双网络跨迭代预测误差改善量过滤 Noisy-TV | `NV3-01` 关键相关工作：`LPM` 依赖跨多步训练历史与双辅助预测网络，而 `NV3-01` 用零额外网络 CRN 成对差分瞬时无偏剥离不可约偶然方差 |
| **NV3-LIT-14** | **ICML 2026** | **DSAC-AID**: Taming Aleatoric Impulse in Off-Policy Reinforcement Learning (`OpenReview:2tcZ8Vl30Q`) | 在 Critic 价值估计中分离偶然与认知不确定性以抑制瞬态高估脉冲 | 与 `NV3-01` 正交互补：前者修 Critic 价值备份，后者解耦重置状态分布优化与占优覆盖率塌缩 |
| **NV3-LIT-15** | **ICLR 2026** | **DR-SAC**: Distributionally Robust Soft Actor-Critic for Reinforcement Learning under Uncertainty (`arXiv:2506.12622`) | $(s,a)$-rectangular KL 不确定集下的分布式鲁棒 SAC | 0.5203 相似度正面斩杀 `NV3-C07` |
| **NV3-LIT-16** | **NeurIPS 2026** *(Spotlight)* | **RSDR**: Distributionally Robust Domain Randomization with Learned Risk-Sensitive Dynamics Samplers | 跨回合静态物理参数的 KL-DRO 指数倾斜与变分摊销物理采样器 | 核弹级正面击穿常规 `NV3-C08`（常规静态参数非矩形 DRO-RL 已红海） |
| **NV3-LIT-17** | **arXiv 2026 / ICML 2026** | **ALCP** (`arXiv:2603.16180`) & **AMS** (*Action Manifold Smoothing*, ICML 2026) & **PPO-PGDLC** (`arXiv:2404.13879`) | 任务空间刚度映射为各向异性 Lipschitz 约束、四阶段 Lipschitz 路径平滑、Lipschitz 正则 Critic | 四面包抄原包装 `NV3-C09`（各向异性 Lipschitz 叙事在 ICML 判 RED） |
| **NV3-LIT-18** | **RSS 2026** | **Distributionally Robust Control via Stein Variational Inference for Contact-rich Manipulation** (`rss22/p061.pdf`) | 接触操控中的 Stein 变分分布鲁棒控制 | 与 `NV3-C07 / C08` 构成 RSS 2026 接触 DRO 近邻，须严明边界 |

---

## 三、9 题残酷四步淘汰漏斗总表（双路独立查重 ∪ 11,902 篇顶会真录用库）

| 候选 ID | 子赛道 | 去壳纯 RL 核心算子 | P-Accept 11,902 篇库最高相似度命中 | 双路去壳查重裁决（A ∪ B） | 最终处置 |
|---|---|---|---|---|---|
| **`NV3-C01`** | 接触塑性 | Spectral Norm + ReDo 休眠重置 + LayerNorm | `ICLR'26 SWD (0.173)` / `ICML'26 SPHERE (0.170)` / `RSS'26 FlashSAC (0.184)` | **A: RED**（经典 A+B 换皮拼盘） | **⛔ 0-GPU 斩杀** |
| **`NV3-C02`** | 非平滑贝尔曼 | 分段接触悬崖下的分布式 HL-Gauss 投影改造 | `ICLR'26 Value Flows (0.251)` / `ICML'26 Path-Coupled Bellman (0.248)` | **A: YELLOW / B: YELLOW**；**CPU 验尸证伪标量缩 $\sigma(s,a)$（KL 恶化 `9.13→15.18`），重构为 Twin-Sample Mixture HL-Gauss 后死谷质量 `0.283→0.000`、KL 降 `5.08×`！** | **🟠 Phase 3 储备下一棒 (`NV3-02: CLIFF-MIX-HL`)** |
| **`NV3-C03`** | 接触塑性 | 曲率门控非对称 Polyak 消目标网络相位滞后 | `ICLR'26 Target-Free Gap iS-QL (0.196)` / `ICML'26 Stable Asynchrony (0.212)` | **A: YELLOW偏红 / B: RED**（被 `TARL NeurIPS'26` + `iS-QL` + `CrossQ` + `AdaQN` 四面合围 + 全局/局部失配） | **⛔ 0-GPU 斩杀** |
| **`NV3-C04`** | 课程重置 | TD-Error / Regret 优先采样重置状态 | `ICLR'26 TRACED (0.174)` / `ICML'26 PACE (0.158)` | **A: RED**（撞死 `PLR / ACCEL / TRACED / PACE / SCOUT / ERC+ACES`） | **⛔ 0-GPU 斩杀** |
| **`NV3-C05`** | **课程重置** | **同重置态 CRN 成对可控方差剥离 Noisy-TV + 逆 $\chi^2$ 占优方差上界闭式对偶重置采样** | `ICML'26 DSAC-AID (0.247, 属 Critic 备份非重置分布)`；`ICLR'26/RSS'26 < 0.17` 零直接撞车 | **A: GREEN-YELLOW（第一优先）/ B: YELLOW（须单一联合定理，硬刚 OmniReset + SFL + TRACED）**；**CPU 0.45s 实测 SNR 60.5×（vs SFL 1.05×）、前沿聚焦 66.9% 且通过 G27 零效应修正！** | **🟢 当轮唯一 Top-1 晋升上卡 (`NV3-01: PAIR-CHI2-RESET`)** |
| **`NV3-C06`** | 课程重置 | 成功率约束最大熵扩张重置分布 + 可行性过滤 | `ICLR'26 Unknown Feasibility (0.147)` / `ICML'26 Mind Your Entropy (0.215)` | **A: RED**（`DORAEMON` ICLR 2024 换壳 + `CURROT / SPDL`） | **⛔ 0-GPU 斩杀** |
| **`NV3-C07`** | DRO-RL | 标准 $(s,a)$-rectangular Wasserstein/KL Robust SAC | **`ICLR'26 DR-SAC (0.5203)`** / `RSS'26 Stein VI DRC (0.355)` | **A: RED**（连简称 `DR-SAC` 都被 ICLR 2026 占用） | **⛔ 0-GPU 斩杀** |
| **`NV3-C08`** | DRO-RL | 跨回合恒定物理参数非矩形对偶 DRO-RL | `RSS'26 Stein VI DRC (0.309)` / `ICML'26 Group DRO RL (0.231)` | **A: RED(ICML) / B: RED(常规) 极窄 YELLOW**（被 `NeurIPS'26 Spotlight RSDR` 正面击穿） | **⛔ 暂斩（仅留 RSS 远期相位优势重构思路）** |
| **`NV3-C09`** | DRO-RL | 定向 $W_1$ / 各向异性 Lipschitz 求解器平滑 | `ICML'26 Focus-Then-Contact (0.317)` / `RSS'26 CoCo-InEKF (0.336)` | **A: RED(ICML) / B: RED(原包装)**（被 `ALCP 2603.16180` + `ICML'26 AMS` + `PPO-PGDLC` 四面包抄） | **⛔ 原包装斩杀（仅留 RSS 远期冲量-动量商空间备选）** |

---

## 四、胜出 Top-1 完整方案：`NV3-01 (PAIR-CHI2-RESET)` —— 面向接触操控有限重置库的“Noisy-TV 崩塌定理与逆 $\chi^2$ 占优方差上界闭式采样”

### 4.1 理论母体锚定（单一联合优化泛函，彻底杜绝 A+B 拼盘）
设公开 3D 接触操控任务具有目标初始状态分布 $\mu_0 \in \Delta(\mathcal{B})$（有限重置状态库 $\mathcal{B} = \{s_1, \dots, s_M\}$，无特权专家轨迹，全部由标准环境 `reset()` 采样）。在线 RL 需要在重置分布 $\mu \in \Delta(\mathcal{B})$ 上采样交互轨迹并优化在目标分布 $\mu_0$ 上的真实性能 $J(\pi; \mu_0)$。

1. **有限样本占优测度覆盖方差界（Theoretical Anchor）**：
   当训练使用重加权重置分布 $\mu$ 而测试评估于 $\mu_0$ 时，任何策略评估或策略梯度的无偏重要性比率 $w(s_0) = \mu_0(s_0)/\mu(s_0)$ 的二阶矩精确满足：
   $$\mathbb{E}_{s_0 \sim \mu}\!\left[w(s_0)^2\right] = \sum_{i=1}^M \frac{\mu_{0,i}^2}{\mu_i} = 1 + D_{\chi^2}(\mu_0 \| \mu)$$
   该反向 $\chi^2$-散度 $D_{\chi^2}(\mu_0 \| \mu)$ 直接控制着由重置课程引起的协变量偏移（CICS）与已学状态遗忘风险。

2. **定理 1（接触悬崖 Noisy-TV 崩塌与方差解耦定理）**：
   将任意重置态 $s_i$ 下的策略回报方差按全方差公式分解为**策略可控方差（Controllable Sensitivity）**与**不可约环境/接触偶然方差（Irreducible Aleatoric Variance）**：
   $$\text{Var}(R \mid s_i) = \underbrace{\mathbb{E}_{\omega}\!\big[\text{Var}_{a \sim \pi}(R(s_i, a; \omega))\big]}_{\mathcal{V}_{\text{ctrl}}(s_i; \pi)\,\text{（真正可学习前沿）}} + \underbrace{\text{Var}_{\omega}\!\big(\mathbb{E}_{a \sim \pi}[R(s_i, a; \omega)]\big)}_{\mathcal{V}_{\text{ale}}(s_i; \pi)\,\text{（不可控接触 Noisy-TV 噪声）}}$$
   - **传统方法失效机理**：对于稀疏 0/1 成功率任务，`SFL (NeurIPS 2024)` 的可学习性得分 $p_i(1-p_i) = \text{Var}(R \mid s_i) = \mathcal{V}_{\text{ctrl}} + \mathcal{V}_{\text{ale}}$ 与 `PLR` 的 `|TD-error|` 均无法区分两项。当存在不可控接触悬崖子集 $\mathcal{S}_{\text{noisy}}$（$\mathcal{V}_{\text{ctrl}} \approx 0$ 但 $p_i \approx 0.5 \implies \mathcal{V}_{\text{ale}} \approx 0.25$ 达到全局极值）时，无约束采样与朴素 $\chi^2$ 投影均会将大量重置预算塌缩至 $\mathcal{S}_{\text{noisy}}$；
   - **零额外网络无偏剥离算子**：利用并行仿真对同一重置态 $s_i$ 与共享随机外扰 $\omega$ 执行**同态成对分叉（Paired Common-State Rollout，$a^{(1)}, a^{(2)} \sim \pi$）**，其成对半方差估计量：
     $$\hat{g}_i(\pi) = \frac{1}{2K}\sum_{k=1}^K \Big(R(s_i, a_k^{(1)}; \omega_k) - R(s_i, a_k^{(2)}; \omega_k)\Big)^2$$
     满足严格无偏恒等式 **$\mathbb{E}[\hat{g}_i(\pi)] = \mathcal{V}_{\text{ctrl}}(s_i; \pi)$**，将不可约偶然噪声 $\mathcal{V}_{\text{ale}}$ 的期望贡献**精确清零**！

3. **定理 2（正则化逆 $\chi^2$ 占优方差上界闭式对偶解与反遗忘壁垒性质）**：
   在单一严格凹泛函下联合最大化可控探索前沿收益并惩罚/硬截断占优重要性方差（防 G27 零效应噪声放大）：
   $$\max_{\mu \in \Delta(\mathcal{B})} \; \sum_{i=1}^M \mu_i \hat{g}_i(\pi) - \lambda_{\text{eff}} \left(\sum_{i=1}^M \frac{\mu_{0,i}^2}{\mu_i} - 1\right), \qquad \lambda_{\text{eff}} = \max(\lambda_{\min},\, \lambda_{\text{budget}}(\rho_{\max}))$$
   其唯一全局最优解具有 **1 维单调精确闭式 KKT 形态**（$O(M \log(1/\epsilon))$ 二分求解，耗时 `< 0.1 ms`）：
   $$\mu_i^* = \mu_{0,i} \sqrt{\frac{\lambda_{\text{eff}}}{\eta^* - \hat{g}_i(\pi)}}, \qquad \text{where } \eta^* > \max_i \hat{g}_i(\pi) \text{ uniquely satisfies } \sum_{i=1}^M \mu_i^*(\eta^*) = 1$$
   - **严格平方根保底壁垒（Anti-Forgetting Barrier）**：对所有 $\mu_{0,i} > 0$ 恒有 $\mu_i^* \ge \mu_{0,i}\sqrt{\lambda_{\text{eff}} / (\eta^* - \min_j \hat{g}_j)} > 0$，对比正 $\chi^2$ 截断归零与无约束 `SFL/PLR`（实测 $\mathbb{E}[w^2] > 5.9 \times 10^4$），彻底根除已学态遗忘；
   - **G27 零效应自动退化**：当所有状态可控方差同构（$\hat{g}_i \approx \bar{g}$）时，$\lambda_{\min} > 0$ 阻止对有限样本抽样涨落过拟合，自动平滑退化回 $\mu_0$。

### 4.2 `< 5s` 纯 CPU 机理验算与 G27 零效应负对照实证（耗时 `0.458 s`）
- **4 分区接触悬崖合成池（$M=60$：15 Easy / 15 Controllable Frontier / 15 Noisy-TV Cliff / 15 Unsolvable，16 对匹配预算）**：
  - **前沿 vs Noisy-TV 信噪比（SNR）**：`SFL p(1-p)` 仅 **`1.05×`**（`0.2442 vs 0.2335`，完全无法分辨），`Ours (Paired Ctrl Var)` 高达 **`60.50×`**（`0.2521 vs 0.0042`）！
  - **重置分布质量与遗忘二阶矩 $\mathbb{E}[w^2]$**：
    - `Uniform (OmniReset)`：Frontier `25.00%` / Noisy-TV `25.00%` / $\mathbb{E}[w^2] = 1.00$
    - `SFL p(1-p)`（无约束）：Frontier `51.12%` / **Noisy-TV `48.88%`** / **$\mathbb{E}[w^2] = 59{,}709.4$（已学态覆盖归零 `0.000`！）**
    - `PLR |TD-error|`（无约束）：Frontier `50.58%` / **Noisy-TV `49.42%`** / **$\mathbb{E}[w^2] = 122{,}097.6$（已学态覆盖归零 `0.000`！）**
    - `SFL + RevChi2`（无成对解耦消融）：Frontier `41.85%` / **Noisy-TV 仍高达 `36.39%`** / $\mathbb{E}[w^2] = 1.49$
    - **`Ours (PAIR-CHI2-RESET)`**：**Frontier `66.92%`** / **Noisy-TV 压至保底 `11.07%`** / **$\mathbb{E}[w^2] = 2.0000$（严格锁预算）** / **最小覆盖比 `min(mu/mu0) = 0.4401 > 0`**！
  - **G27 零效应负对照（50 随机试验，全 60 态同构）**：随机半区质量均值 `49.43%`（无循环偏置），`max E[w^2] <= 2.0` 100% 受控；精确同构下 `TV(mu*, mu0) = 0.000000`。

### 4.3 `l40s-1` 30 分钟 Tier-1 严格 FP32 实验设计（公开 3D `MetaWorld-v3`）
- **环境与硬件**：`l40s-1`（NVIDIA L40S 48GB + 224 核 CPU），使用已核实的 `/root/gpufree-data/vla_flow_tts/venv_mw/bin/python`（`torch 2.7.1+cu128`, `mujoco 3.3.0`, `metaworld v3`），全线 **`torch.float32` + `allow_tf32=False`**。
- **公开 3D 接触基准（黄金分辨区 + 双场景防作弊）**：
  - 选用经典接触操作 3D 任务 **`peg-insert-side-v3`**（紧公差侧插，纯原生 3D MuJoCo 接触动力学）与 **`assembly-v3`**（套环插柱）中 20–35 分钟内可跑完 3-Seed 的公开分辨区任务；构建 $M=64$ 固定唯一初始状态池 $\mathcal{B}$（打印验证 `len(set(init_state_idx)) == 64`）。
  - **双场景诚实同测**：
    1. **Clean 3D（原生无外扰 `peg-insert-side-v3`）**：检验自然异质难度下是否不输且超越 `Uniform` / `SFL` / `PLR`；
    2. **Contact-Stochastic 3D（含真实物理局部滑脱/执行器微扰区域的 `peg-insert-side-v3`）**：模拟真实桌面局部低摩擦/传感器抖动导致 25% 重置态存在强偶然翻转（Noisy-TV），严格匹配同总环境步数（成对分叉计入真实步数，绝不偷步数！），在全 $M=64$ 留出目标分布 $\mu_0$ 上评估真实闭环成功率！
- **满配公平现代 RL 基座（G8 / G20）**：
  - 骨干：**SimBa-Residual + LayerNorm + AdamW (`weight_decay=1e-4`) SAC**（严格 FP32，连续动作联合 `log_prob` 沿动作维 `.sum(dim=-1)`）；
  - **Step 0 公平 3-LR 扫优**：先在 `Uniform-Reset` 上独立扫描 `lr ∈ {1e-4, 3e-4, 1e-3}` 锁定最优基线 LR；
  - **5 臂同预算 CRN 对比（每臂 3 Seeds，预算 25–35 分钟总墙钟 + 18 分钟 `Fuse-1` 早停熔断）**：
    1. `arm0_uniform_omnireset`（公平满配均匀重置）
    2. `arm1_sfl_p1mp`（NeurIPS 2024 `SFL` 可学习性重置）
    3. `arm2_plr_tderr`（ICML 2021 `PLR` TD-error 优先重置）
    4. `arm3_sfl_revchi2_nodisentangle`（消融：无成对去噪 + 逆 $\chi^2$ 投影）
    5. **`arm4_ours_pair_chi2_reset`**（完整方法：同态成对可控方差 + 正则逆 $\chi^2$ 闭式对偶）

---

## 五、Phase 3 储备下一棒（`Reserve-Next`）：`NV3-02 (CLIFF-MIX-HL)` —— 接触价值悬崖下的非均值混合分布贝尔曼投影

- **0.45s CPU 验尸关键发现**：原始设想“在标量期望中心缩小 HL-Gauss 带宽 $\sigma(s,a)$”被 CPU 验算当场证伪（死谷质量不降反升，KL 从 `9.13` 恶化至 `15.18`）；改为 **先将双动作扰动样本各自做 HL-Gauss 分类投影，再在概率单纯形上取混合分布（Anti-Mean-Collapse Twin-Action Mixture HL-Gauss）** 后，接触悬崖死谷 `[0.35, 0.70]` 的错误质量从 **`28.28%` 直接清零至 `0.00%`**，悬崖区 KL 散度暴降 **`5.08×` (`11.94 → 2.35`)**，且在 G27 纯平滑零跳变对照下无负损伤（`KL = 0.008`）。
- **定位**：作为 `NV3-01` 排队期间的 Phase 3 深度预研储备（纯 `ICML 2027 Main` 理论算子，硬刚 `SimBaV2/FastTD3 HL-Gauss`、`DySEL 2607.01880` 与 `QR-DQN/IQN`）。
