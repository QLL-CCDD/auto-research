# BATCH-NV3 永动赛道增量预研日志（排队空窗期零闲置储备）

> **赛道代号**：`TRACK_ID = NV3`（去 VLA / 去 BC / 去扩散流场 · 具身连续控制在线 RL 训练动力学、课程重置与跨物理 DRO 鲁棒优化）  
> **当前在队作业（Max-1 令牌占用）**：`P117` (`p117_nv3_pair_chi2_reset_tier1`) —— **`NV3-01: PAIR-CHI2-RESET`**（`experiments/nv3_pair_chi2_reset/run_tier1.py`，MetaWorld-v3 `peg-insert-side-v3` 双场景 5 臂 × 3 Seeds，3-LR 公平调优 SimBa-LN-WD SAC，严格 FP32）。

---

## Round 1 排队空窗期储备（2026-12-13 17:45 CST）

### 下一棒 `Reserve-Next #1`：`NV3-02 (CLIFF-MIX-HL)` —— 接触价值悬崖下的非均值混合分布贝尔曼投影（纯 `ICML 2027 Main` 理论算子）

1. **核心痛点与 CPU 验尸反直觉发现**：
   - 2025–2026 现代高吞吐强 RL 基座（`SimBaV2` ICML'25 Spotlight、`FastTD3` 2025、`FlashSAC` RSS'26、`REPPO / FERPO`、`HL-Gauss PPO` CoLM'26）普遍用 **HL-Gauss 分类交叉熵 Critic** 替代 MSE 回归；近期改进（`AHL-Gaussian` ICLR'25、`DySEL` RLC'26 `arXiv:2607.01880`）均聚焦于学习全局支集端点 $[v_{\min}, v_{\max}]$。
   - **被社区忽视的接触悬崖数学病灶（Anti-Mean-Collapse Theorem）**：在刚体接触操控（插销/抓取/装配）的临界接触面 $g(s,a)=0$ 两侧，目标动作平滑（Target Policy Smoothing）或随机策略动作采样 $a'_1, \dots, a'_K \sim \pi(\cdot|s')$ 会分别落入“接触成功高值模态 $Q^+$”与“撞边失败低值模态 $Q^-$”。现有 `FastTD3 / SimBaV2 / HL-Gauss` 均先对目标取标量均值 $\bar{y} = r + \gamma \mathbb{E}[Q_{\text{target}}]$ 再做单峰高斯投影 $\Phi_{\text{HL}}(\bar{y})$——**这在接触悬崖处凭空将 `28%–90%` 的概率质量塞入两峰之间物理上完全不可能存在的“价值死谷（Dead Valley）”**！
   - **0.46s CPU 验尸证伪与修正**：
     - 朴素设想“缩小局部带宽 $\sigma(s,a)$”反而将质量更尖锐地锁死在不可能死谷中，悬崖区 KL 散度恶化（`9.13 → 15.18`）；
     - 修正为 **先投影再混合（Twin-Action Antithetic Mixture HL-Gauss）**：用一对反对称微扰动作 $a'_+ = \mu(s') + \epsilon,\, a'_- = \mu(s') - \epsilon$ 分别计算目标分布再在单纯形上混合 $p_{\text{mix}} = \frac{1}{2}(\Phi_{\text{HL}}(y_+) + \Phi_{\text{HL}}(y_-))$（0 额外环境步、仅 1 次并行 target forward），CPU 实测将接触悬崖死谷质量从 **`28.28% → 0.00%`**，悬崖区 KL 散度暴降 **`5.08×` (`11.94 → 2.35`)**，且在 G27 纯平滑零跳变对照下无负损伤（`KL = 0.008`）！
2. **纯 RL 去壳防撞车边界（`delta_boundary`）**：
   - 区别于 `DySEL (2607.01880)` / `AHL-Gaussian`（只改支集 $[v_{\min}, v_{\max}]$ 仍做标量均值单峰投影）；
   - 区别于传统 `C51 / QR-DQN / IQN`（高维连续控制下 `C51` 的单样本投影仍依赖单动作采样且在 `FastTD3 / SimBaV2` 中被 HL-Gauss 取代；`NV3-02` 将正面与 `Fixed HL-Gauss`、`DySEL`、`QR-DQN` 和 `SimBaV2-MSE` 同场 3-LR 公平对比！）。
3. **预设 `l40s-1` 25 分钟 Tier-1 方案（待 `NV3-01` 结清令牌后按需触发）**：
   - 基准：`MetaWorld-v3` 紧公差接触三联（`peg-insert-side-v3`, `assembly-v3`, `bin-picking-v3`，原生稀疏/半稀疏接触悬崖）；
   - 对比 5 臂（同 3-LR 调优 `FastTD3 / SimBa-SAC` 严格 FP32）：`MSE-Critic`、`Fixed-HL-Gauss`、`DySEL-Support-HL`、`QR-DQN-Critic`、`Ours (Twin-Mixture-HL)`。

---

### 下一棒 `Reserve-Next #2`：`NV3-03 (IMPULSE-QUOTIENT-CRITIC)` —— 跨物理求解器（MuJoCo 软接触 vs 刚性硬接触）的冲量-动量商空间 Critic 不变性（`RSS 2027` 专用储备）

1. **去壳重构要点（吸取 `NV3-C09` 查重教训）**：
   - 彻底抛弃已被 `ALCP (2603.16180)` + `AMS (ICML 2026)` + `PPO-PGDLC (2404.13879)` 撞穿的“各向异性 Lipschitz”主叙事；
   - 从非平滑接触力学 Moreau 测度微分包含切入：在单控制步 $\Delta t$ 内，不同物理求解器（`MuJoCo solref/solimp` 刚度/阻尼/求解器迭代数切换，或 `PhysX ↔ MuJoCo`）在**瞬时接触穿透深度与峰值法向力**上剧烈漂移，但在**步积分广义冲量-动量转移 $\Delta p = M(q)(v_{t+1}-v_t)$** 上保持 $O(\Delta t)$ 跨求解器一致。
   - **后续 CPU/0-GPU 验尸门槛**：在立项前，先用 `l40s-1` 的 `mujoco 3.3.0` 跑 30 秒纯仿真频谱诊断（对比 `solref=[0.02,1]` 软接触 vs `solref=[0.002,1]` 超硬接触 + `noslip_iterations=0 vs 10` 的轨迹差异），验证跨求解器 Critic 退化确实主要由法向微穿透伪影驱动，再决定是否立项。

---

### Round 1 空窗期补验（2026-12-13 18:11 CST · 算力扩容核查 & `NV3-02` 端到端梯度下降验算）

1. **全池空卡与 `l40s-1` 巡检**：
   - 执行 `find_idle_gpu.py` + `gpu-manager/client.py status`：当前远端空卡 `0/6`（`4090_first_use` 与 `qianlei-2` 正满载 `a2r` 训练，`4090-A/C/D` 未登记忙，禁区 `4090_youxian1/2` 严格未触碰）；
   - `l40s-1` 队列：`P114 (W2-07)` 运行中，`P115 (NV1)`、`P116 (NV4)`、**`P117 (NV3-01: PAIR-CHI2-RESET)`**、`P118 (NV2)` 依次排定。保持 `P117` 稳排 `l40s-1`，待任一空闲卡释放或 `P117` 轮到即刻推进。
2. **`NV3-02 (CLIFF-MIX-HL)` 新算子 ICML 2026 扫库与 3.42s 端到端梯度下降验算**：
   - `P-Accept` 扫 `ICML 2026`（6,341 篇）最高相似度仅 `0.2509`（`Focus-Then-Contact` / `Path-Coupled Bellman Flows 0.1607`），**0 直接算子撞车**；
   - 3.42s 端到端 RBF-Softmax 梯度下降实测（300 步，`K=51` 精确支集 `[0,1]`）：
     - **接触阶跃悬崖区**：`Scalar-HL` 悬崖 KL = **`0.8492`** → **`Twin-Mixture-HL` = `0.2584`（降 3.29×）**；死谷 `[0.35, 0.70]` 错误质量 **`39.13% → 8.77%`（降 4.46×）**；尾部 `CVaR-25%` MAE **`0.0595 → 0.0457`（-23.2%）**；
     - **G27 纯平滑零悬崖负对照**：`Twin-Mixture-HL` KL = `0.1747` vs `Scalar-HL` `0.2033`（零退化无偏）。
   - 结论：`NV3-02 (CLIFF-MIX-HL)` 已具备随时秒接 `NV3-01` 的完整理论、查重与 CPU 验算就绪度。


---

## Round 3：`NV3-03 (V-DECOUPLED-DRO)` — Phase 1 双路去壳查重 + 等 KL 半径对偶 CPU 验算（2026-12-13）

### 1. 核心科学问题与定理结构
- **靶向痛点**：在回合恒定接触物理随机化（Episode-Constant Domain Randomization，如指垫-物体滑移摩擦、物体质量、滑轨/铰链阻尼与接触刚度 `solref`）的非矩形 DRO-RL 中，经典批内风险重加权方法（`EPOpt`、`Trajectory-Tilted KL-DRO`）使用单轨回报 $R(\tau_b)$ 构造权重 $w(R(\tau_b))$ 并乘到策略梯度中。
- **定理 1（Action-Weight Covariance Bias & G27 Zero-Shift Failure）**：因为 $R(\tau_b)$ 依赖采样动作序列 $a_{0:T}$，批内轨迹风险权重必然引入非零协方差偏置 $\mathbb{E}_\xi[\mathrm{Cov}_{a\sim\pi}(w(R(\tau)), \nabla\log\pi(\tau) A(\tau) \mid \xi)] \neq 0$；即便物理偏移为零（$\xi \equiv \xi_0$，G27 零效应对照），轨迹风险权重依然打满 KL 半径去放大动作探索噪声，偏离风险中性最优解。
- **定理 2（Pre-Update Frozen Asymmetric Value Duals）**：训练期利用模拟器天然已知物理参数 $\xi_b$ 训练非对称 Critic $V_\phi(o_t, \xi_b)$（**推理期 Actor 100% 盲观测零特权**）。每轮更新**先使用更新前冻结的 $V_{\phi_{\text{old}}}(o_{0,b}, \xi_b)$** 求解带温度下界正则 $\eta \ge \eta_{\min}$ 的 1D 精确凸对偶 KL-DRO：
  $$\min_{\eta \ge \eta_{\min}}\; \eta \log\!\left(\frac{1}{B}\sum_{b=1}^B \exp\!\left(-\frac{V_{\phi_{\text{old}}}(o_{0,b},\xi_b) - \bar{V}}{\eta}\right)\right) + \eta \delta$$
  得到对联合初始条件-上下文 $(o_0, \xi)$ 的非矩形 KL-DRO 权重 $w^*_b$：
  1. 严格满足 $w^*_b \perp a_{0:T} \mid (o_{0,b}, \xi_b) \implies \mathrm{Cov}_a = 0$，梯度误差严格受控于 $O(\|\epsilon_\phi\|_\infty / \eta)$；
  2. 硬性保证有效样本量下界 $\mathrm{ESS}/B \ge \exp(-\delta)$（彻底避免高 $\beta$ 下的 ESS 坍塌）；
  3. 原始未标准化值差配合 $\eta \ge \eta_{\min}$ 在零物理偏移下自动将有效 KL 坍缩至近零（严格通过 G27 零效应检验）。

### 2. 双路独立去壳查重裁决（48 条查询 + 11,902 篇顶会扫描）
- **独立检索员 A (`a5505e6a-...`)**：**YELLOW**
- **独立检索员 B (`d5c50870-...`)**：**YELLOW**
- **P-Accept 本地顶会扫描（ICML 2026 + ICLR 2026 + RSS 2026 共 11,902 篇）**：最高文本相似度 `0.27`，无 1:1 撞车。
- **核心竞品与严格切割**：
  - **RSDR（Jeong & Yang, NeurIPS 2026 Spotlight）**：覆盖了非矩形 KL 正则 Entropic-Risk DRO 外层目标与非对称 Critic PPO 架构，但采用**学习变分动力学采样器 $q_\psi(\xi)$ + 标准 PPO**（**绝不污蔑 RSDR 存在动作-权重协方差偏置！**）。我们的不可替代边界（`delta_boundary`）：① 形式化分解并实证批内轨迹回报风险加权的动作-权重协方差偏置；② 免采样器、零额外生成器、内置 ESS 下界保护与 G27 零偏移自动退化；③ 适用固定起点库/非参数高维上下文；④ **Tier-1 正面纳入 `RSDR_Sampler_PPO` 同场公平对比**。
  - **SPDL / SPDR（Klink et al., NeurIPS 2020, `arXiv:2004.11812`）**：正温度 $V(s_0, c)$ KL 倾斜课程采样器母体。
  - **CeSoR（Greenberg et al., NeurIPS 2022, `arXiv:2205.05138`）**、**EPOpt（ICLR 2017）**、**RAPO（`arXiv:2604.10974`）**、**Informed AAC（ICML 2026, `arXiv:2509.26000`）**。

### 3. 严格等 KL 半径（$\delta=0.35,\ \eta_{\min}=0.8$）CPU 验算结果（30 trials）
- **困难接触物理偏移（`hard_contact_physics_shift`）**：
  - `Blind_DR_PPO`: worst20 = `-3.5803 ± 0.1067`
  - `Asym_DR_PPO`: worst20 = `-3.6269 ± 0.0574`
  - `Blind_EPOpt_CVaR`: worst20 = `-2.9305 ± 0.1519` (leakage `0.3296`)
  - `Blind_RSDR_TrajKL`: worst20 = `-2.6741 ± 0.1501` (leakage `0.2773`)
  - `Asym_TrajKL_DRO` (Veto-1): worst20 = `-2.8852 ± 0.2296` (leakage `0.2224`)
  - **`Ours_V_Decoupled_DRO`**: worst20 = **`-2.5770 ± 0.0450`**（方差较 `Asym_TrajKL` 骤降 **5.1×**，leakage `0.0710` 降 **3.1×–4.6×**）
- **G27 零物理偏移负对照（`g27_zero_physics_shift_null`）**：
  - `Asym_TrajKL_DRO`: `kl_eff = 0.3500`（满打噪声），`leakage = 0.2972`，`worst20 = -0.0377 ± 0.0332`
  - **`Ours_V_Decoupled_DRO`**: `kl_eff = 0.0532`（自动坍缩 **6.6×**），`leakage = 0.0227`（降 **13.1×**），`worst20 = -0.0263 ± 0.0098`


---

## Phase 3 储备预研：`Reserve-Next (NV3-04: INFO-REGRET-DRO)` — 破除含不可解物理子域下的 DRO 过度保守瘫痪（2026-12-13）

- **问题定义**：当宽域接触物理随机化包含 20% 物理不可解子域（如极端低摩擦冰面/超载质量，任何盲策略或特权策略均跌倒失败）时，所有最小化绝对回报的 DRO 算法（`EPOpt`、`RSDR`、`V-DRO`）都会把大部分权重/采样预算死锁在不可解子域，引发 **Over-Conservatism Collapse**，导致可解困难物理域表现反而劣于均匀 `DR_PPO`。
- **核心算子（`INFO-REGRET-DRO`）**：在严格等总环境步数预算下（如 16% 并行环境运行轻量在线特权锚点 $\pi_{\text{priv}}(o_t,\xi)$，84% 运行盲观测部署策略 $\pi_{\text{blind}}(o_t)$），采用更新前冻结的双非对称 Critic 构造**可解信息遗憾势能**：
  $$r_{\text{regret}}(o_0, \xi) = \max\!\left(0,\; V^{\text{priv}}_{\phi_{\text{old}}}(o_0, \xi) - V^{\text{blind}}_{\psi_{\text{old}}}(o_0, \xi)\right)$$
  送入精确 1D 正则化 KL-DRO 对偶求解器（$\delta,\ \eta_{\min}$）。不可解物理域满足 $V^{\text{priv}} \approx V^{\text{blind}} \implies r_{\text{regret}} \approx 0$，自动免受对手劫持。
- **0-GPU 初步去壳扫描**：`ICML 2026`（6,341 篇）最高相似度 `0.314`（Nested DRO），OpenReview 2024–2026 中 Minimax-Regret DRO 仅见于多模态监督学习与离散博弈/迷宫 UED，连续控制物理 DRO-RL 尚无撞车（待若启用 `NV3-04` 时再派发双独立检索员做完整 Q1–Q4 查重）。
- **CPU 反例与 G27 验算结果（[cpu_nv3_04_info_regret_dro.py](file:///C:/Users/33539/.gemini/antigravity/brain/d0075014-4078-459a-8f78-a45e70e4babe/scratch/cpu_nv3_04_info_regret_dro.py)，30 trials）**：
  - **含 20% 物理不可解冰面陷阱 + 20% 可解困难区**：
    - `DR_PPO`：`solv_hard = -2.4416 ± 0.2162`，`trap_mass = 0.2002`
    - `V_DRO_MinReturn`：`solv_hard = -3.0053 ± 0.1549`（严重保守瘫痪！），`trap_mass = 0.6251`
    - `Traj_KL_DRO`：`solv_hard = -1.6024 ± 0.2925`，`trap_mass = 0.6066`
    - **`Ours_InfoRegret_DRO`**：`solv_hard = -1.5544 ± 0.2843`（较 `DR_PPO` `+0.89`、较 `V_DRO` `+1.45`），**`trap_mass = 0.2268`（较常规 DRO 压降 2.76×）**！
  - **G27 零物理偏移负对照**：`Ours_InfoRegret_DRO` 自动将 `kl_eff` 坍缩至 **`0.0035`**，`-0.0002 ± 0.0002`（近零偏差），而 `Traj_KL_DRO` 仍将 `kl_eff = 0.45` 满打噪声。


---

## Round 4：`NV3-04 (STEIN-PG)` — 活体 X 光诊断 + 双路查重 + CPU 验算 + Tier-1 上卡（2026-12-13）

### 1. 0-GPU 淘汰备选记录（零耗卡防撞车）
- **`ASTC`（Critic 端尺度不变动作梯度共识正则）**：独立检索员 A/B 查出 ICLR 2027 在审同期撞车稿 **`DAGA`（OpenReview `NOZkpd5aDo`）**、**`PAVE`（ICML 2026 Oral, `arXiv:2601.22970`）** 及 **`EDAC`（NeurIPS 2021）**；且 CPU 验算独立暴露强拉齐导致 Twin Collapse（`actor_regret = 1.0551` 劣于 `Vanilla 0.9378`）→ **0-GPU 斩杀**。
- **`CONIC-MINIMAX-PG`（裸 MGDA 凸包投影）**：CPU 验算证实在高维正交噪声（`cos ≈ 0.15`）下劣于原生 `Min_Q`（`0.9615` vs `0.8432`），且存在参数空间非保守向量场、Value-Blindness、Wendel 定理多集成零梯度死锁与 SAC 熵温度失衡 → **0-GPU 淘汰并演进为 `STEIN-PG`**。

### 2. Phenomenology-First 活体 X 光病理证据（`Walker2d-v5`, `SimBa-LN-WD SAC`, 严格 FP32）
- 60k 步实测：标量分歧 `|Q1 - Q2| = 1.85` 相对 `Q ≈ 215` 仅 **`0.86%`**，但策略动作处两网动作梯度余弦相似度 **`pi_act_cos = 0.150`（夹角 81.4° 近乎正交！）**，且 `state_gnorm / act_gnorm = 19.3×`（`105.19` vs `5.45`）。

### 3. 核心算子 `NV3-04 (STEIN-PG)` 与 58 查询双路查重边界
- **算子**：零 Critic 修改、零二阶导、零超参调优，1-pass 向量化一阶 `autograd.grad` 计算 $(g_1, g_2)$ 后取经验贝叶斯 / James-Stein 交叉内积信号占比 $\gamma_{\text{Stein}}(s) = \mathrm{clip}(\frac{\max(0, \langle g_1, g_2 \rangle)}{\|\frac12(g_1+g_2)\|^2 + \varepsilon}, 0, 1)$ 与批归一化状态权重 $\tilde{w}(s) = \frac{\gamma(s)+\tau}{\overline{\gamma+\tau}}$（严格 $\text{mean}(\tilde{w}) \equiv 1.0$），加权完整 SAC Actor 损失 $\tilde{w}(s)(\alpha\log\pi - \min(Q_1, Q_2))$，同时保证 MaxEnt 玻尔兹曼不动点不变、保守 KL 势场、恒定有效步长与 G27 零噪声精确恒等退化。
- **CPU 验算（40 trials）**：`Ours_Stein_MinQ` `regret = 0.5464 ± 0.0406`（较 `Min_Q 0.8432` **-35.2%**，较 `CosineGate 0.6566` **-16.8%**，std 降 **3.1×**，G27 零噪声 `0.0000`）。
- **上卡状态**：已通过 `audit_preflight.py` 0 ERROR 与 `LINT_PASS v4 (71 IDs)`，于 `4090-C` GPU 0 启动 6 臂 × 5 Seeds（`Walker2d-v5` + `Hopper-v5`，PID `923345`，`rec-1213-225052-5bbe5d`）。


---

## Round 5：`NV3-05 (EPI-PHYMIX)` — 战略大升级：无特权非平稳接触物理切换下的陈旧回放毒化 × Critic 塑性耦合破局（2026-12-14）

### 1. 前置双路地形扫描与 0-GPU 红灯截杀记录
- **`CONTRACT-TD / BATCH-PROJ-TD`（纯 LayerNorm 无 Target SAC）**：双路 52 条去壳检索触发 **RED 拦截**——全参数动态混合直撞 **Baird (ICML 1995)** 原始超平面投影，且 2024–2026 赛道已被 `CrossQ / CrossQ+WN / Akrour (ICLR'24) / PQN (ICLR'25) / iS-QL (ICLR'26) / Gi-SAC (RLC'26 Outstanding)` 六重堵死；末层等范数特征亦存在斜率反号漏洞 → **0-GPU 叫停，零算力浪费**。

### 2. `NV3-05 (EPI-PHYMIX)` 核心机理与 51 查询双路过审
- **靶向双病理耦合死锁（Bellman Contamination × Critic Plasticity Lock-in）**：
  1. 仅用最近 `2,048` 步洁净在线微窗 $\mathcal{D}_{\text{now}}$ 拟合轻量 $K=3$ 微型前向动力学集成 $(\hat{f}_1, \hat{f}_2, \hat{f}_3)$，采用 **Prequential（更新前）75% 分位校准 $\sigma_{\text{pre}}^2$** + **集成认知方差护盾 $\lambda_{\text{epi}}\mathrm{Var}_k[\hat{f}_k]$** 构造条件物理一致性核 $w_{\text{phy}}(i) = \exp(-\kappa \max(0, z_i - c_0))$；
  2. **ESS 自适应洁净微窗混合**：$\alpha_g = \mathrm{clip}(\bar{w}_{\text{phy}}/0.80, 0, 1)$ 混合过滤后全局池与洁净微窗 $\mathcal{D}_{\text{now}}$（彻底杜绝突变初期旧样本残渣归一化毒化；静态期 $\alpha_g\approx 1$ 零损耗；突变瞬间 $\alpha_g\to 0$ 秒切洁净新物理；周期回归瞬间 $\alpha_g$ 回弹零清空复活 Phase 1 全量历史样本！）；
  3. **低认知不确定度重叠子集门控 Critic 塑性**：仅在遭遇全新未知物理体制致 $\bar{w}_{\text{ov}}$ 骤降时触发 Critic-only Shrink-and-Perturb + Critic Adam 状态清零 + 温和熵软回弹（保留 Actor 防 0 分断崖，回归旧物理不触发）。
- **双路查重裁决（51 条检索 + P-Accept 11,902 篇扫描）**：双 `YELLOW` 过审，清晰切割 `OMPO (ICML'24 Oral)`、`DEER (2509.15032)`、`SWD (ICLR'26)`、`CAWM (RSS'26W)`、`VGDF` 与 `Asadi (NeurIPS'23)`。
- **3 阶段非平稳 + G27 静态 CPU 验算（25 trials）**：四项指标全满贯——`Ours_PhyMix_Plasticity` 总 MSE `0.0599 ± 0.0081` 全面击败 `Vanilla (0.5330)`、`Pure_Plasticity (0.5758)`、`SWD (0.2660)`、`HardFlush (0.0942)`、`SlidingWindow (0.0859)`，Phase 3 周期回归降 `-47.1% / -42.7%`，G27 静态 `0.0015` vs `Vanilla 0.0016` 零损耗。
- **上卡状态**：已通过 `LINT_PASS (v4) 76 IDs` 与 `audit_preflight.py 0 ERROR`，于 `4090-C` GPU 0 启动 7 臂 × 5 Seeds（`HalfCheetah-v5` + `Ant-v5`，PID `2704278`，`rec-1214-...`）。


---

## Round 5 修复重跑与 Phase 3 Reserve-Next 预研（2026-12-14）

### 1. `NV3-05 (EPI-PHYMIX)` 首轮 2-Seed 诊断修复与 `l40s-1` 入队（`P131`）
- **首轮 2-Seed 实证亮点**：`wP1(1/2/3)` 在 2/2 Seeds 上分别达 **`0.931 → 0.052 → 0.771`** 与 **`0.935 → 0.050 → 0.880`**（18× 静音 + 17× 零清空复活），突变后 1,944 步单次精准检出、静态/回归 0 误触发；`Ours_EpiPhyMix_Only (1397)` 已 2/2 击败 `Vanilla (1218)`、`SWD (1252)`、`HardFlush (592)`、`Pure_Plasticity (911)`。
- **三处代码 Bug 定点修复**（已过 `py_compile` + `audit_preflight.py` 0 ERROR，顺延入队 `l40s-1` `p131_nv3_epi_phymix_tier1` 严格 FP32）：
  1. Actor（与 `log_alpha`）同步启用 `w_phy` 物理加权 + `alpha_g` 洁净微窗混合，切断 Phase 2 冰面毒状态污染 Phase 3 Actor；
  2. 恢复 `phase_steps=50,000, batch_size=256, critic_updates_per_chunk=4, policy_delay=1`，让 Phase 1 充分成熟至 `2,000–4,000+` 高分步态供 Phase 3 复活；
  3. Critic 塑性由全网 `30% S&P` 改为 **Head-Only `25% S&P` + Critic Adam 动量清零**，完整保留跨物理底层运动学表征。

### 2. Phase 3 排队空窗期 Reserve-Next 独立双路查重与淘汰
- **Reserve-R2 (`CONTROLLABILITY-FRONTIER-RESET`) → 0-GPU 淘汰（高危偏红 `YELLOW`）**：直撞 `Karino et al. (2020)`、`RARE (ICAPS 2024)`、`Medical Dead-ends (NeurIPS 2021)` 与 `SGS (CoRL 2026)`，且存在稀疏奖励初期 $Q^\pi$ 平坦误杀可控前沿 + 连续动作均匀采样 OOD 幻觉假阳性两大致命漏洞，果断止损不耗卡。
- **Reserve-R1 (`INFO-REGRET-DRO`) → 保留为下一棒首席备选（`YELLOW`，需补可辨识性防线）**：
  - 本地 `P-Accept` 11,902 篇顶会真录用库（`ICML / ICLR / RSS 2026`）最高相似度 `0.415`（`DR-SAC`），零 1:1 撞车；
  - 独立查重员 A 暴露核心理论深水区——**观测不可辨识陷阱（Observational Unidentifiability Trap）**：若某物理子域特权可解但盲观测信息论不可辨识，$V^{\text{priv}}-V^{\text{blind}}$ 反而极大导致 DRO 误锁伪可解子域；若后续激活为 `NV3-06`，须在识别窗后评估或理论显式约束历史可辨识性条件，并正面对比 `RSDR`、`FARR`、`PAIRED/SFL`、`CeSoR`。
  - **arXiv API 实名验真清单**：
    - `arXiv:2012.02096v2` (2020-12-03): Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design
    - `arXiv:2408.15099v3` (2024-08-27): No Regrets: Investigating and Improving Regret Approximations for Curriculum Discovery
    - `arXiv:2402.12284v2` (2024-02-19): Refining Minimax Regret for Unsupervised Environment Design
    - `arXiv:2506.19997v5` (2025-06-24): TRACED: Transition-aware Regret Approximation with Co-learnability for Environment Design
    - `arXiv:2207.09597v2` (2022-07-19): Feasible Adversarial Robust Reinforcement Learning for Underspecified Environments
    - `arXiv:2410.19715v2` (2024-10-25): Adversarial Environment Design via Regret-Guided Diffusion Models
    - `arXiv:2511.05694v3` (2025-11-07): Distributionally Robust Self Paced Curriculum Reinforcement Learning
    - `arXiv:2509.26000v3` (2025-09-30): Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access
    - `arXiv:2205.05138v2` (2022-05-10): Efficient Risk-Averse Reinforcement Learning
    - `arXiv:1610.01283v4` (2016-10-05): EPOpt: Learning Robust Neural Network Policies Using Model Ensembles
