# 远程方向调研与立项合同：`AR103-01` — `FME-NO`（Friedrichs-Metric Exponential Neural Operators）

- **提交时间**：`2026-12-25` | **战线**：`AR103`（`solver_wm_neural_op` · `chat:c-b468de7529`）
- **目标会议**：**`ICML 2027` Main Track**（严守 8 页正文口径，`search-peers --venue ICML --top 10` 均相似度 **`0.186 ≥ 0.15`**，`position_anchors = 0/10`）
- **分支与目录**：`remote-exp/AR103-01` | `experiments/remote_20261225_AR103_01_friedrichs_metric_exp_no/`
- **参考核心锚点论文**：
  1. **SGNO** (`arXiv:2602.18801`, ICLR 2027, avg=3.33, OpenReview `uOGfQAZiCJ`) — 标量周期 PDE 谱生成元与对角 $\phi_1$-ETD
  2. **SSP** (`arXiv:2605.10154`, 2026-05) — 潜空间结构谱传播器 + 欧氏正规性惩罚 $\mathcal{L}_{\mathrm{norm}}$
  3. **CoEvol-NO** (ICML 2026 Spotlight, `pG9Wn3Aheq`) & **Extending FNO for Coupled PDEs** (ICLR 2026, `rtUT5Wic10`) & **ALR** (`arXiv:2610.21370`, ICLR 2027)
- **已核查避坑墓碑与去重边界**：
  - 彻底避开 `NV103-02`（1D KS 全带宽 FNO+Pushforward 已饱和 96.75%，严禁采用 1D KS）与 `NV10-04`（0 学习模型自造沙箱 `mean_sim=0.103`）；
  - 彻底避开全部本地 15 活题（`NV10-01..05`、`NV601-01..03` 可变形体子空间预条件、`NV501..505` 视觉 JEPA/RSSM/TD-MPC2）及同批 `AR101/AR102/AR104/AR105/AR106/AR107`；
  - 实核排除陷阱基准：`PDEBench 2D_CFD`（仅 $T=21$ 步）、`PDEBench 2D_rdb`（公开 `.h5` 仅 1 通道 $h$）、`The Well euler_multi_quadrants_periodicBC`（5.17 TB）、`shear_flow v1.0`（初态泄漏）。

---

## 一、头号候选 `AR103-01`：`FME-NO`（Friedrichs-Metric Exponential Neural Operators for Stable Long-Horizon Multi-Field PDE Rollouts）

- **题型与方向**：`方法创新` | `Neural Operator × Numerical Exponential Integrators`（纯物理/数值结构神经算子，不硬凑融合）
- **核心科学问题（1 句大白话）**：为什么现有谱稳定性神经算子在耦合多场 PDE 长程推演（如可压辐射剪切流、多场流体、耦合反应扩散）上依然陷入“不稳爆炸 vs 过度阻尼”的两难——如何在不破坏物理非正规跨场波耦合（势能↔动能/声波/剪切交换）的前提下，让神经算子的线性传播子与非线性指数积分器在长程 100–200 步推演中同时严格能量稳定且零人工耗散？

### 1.1 上游工作谱系与独立漏洞解剖（基于原文公式与实验切片，非照抄 Limitation）

- **承接的上游 3 篇演进脉络**：
  1. **SGNO** (`arXiv:2602.18801`, ICLR 2027, 3.33)：指出长程推演不仅因振幅爆炸，更因相位漂移 $n|\varepsilon|$ 线性脱轨；提出单位圆盘线性傅里叶映射 $|m_{\mathbf{k}}|\le 1$ + 共享谱生成元指数积分器 $\phi_1(\Lambda_\ell)$，但全篇**严格限定标量场且 $\Lambda_\ell$ 为实非正对角阵**，跨通道交互全被丢进无稳定性保障的非线性残差。
  2. **SSP** (`arXiv:2605.10154`, 2026-05)：注意到非正规算子引发瞬态增长，但仍保持**通道对角**并额外加软惩罚 $\mathcal{L}_{\mathrm{norm}}=\sum_\ell\|\bar{K}_\ell\bar{K}_\ell^H - \bar{K}_\ell^H\bar{K}_\ell\|_F^2$ 强推**欧氏正规性（Euclidean Normality）**。
  3. **Extending FNO for Coupled PDEs** (ICLR 2026, `rtUT5Wic10`) & **GENERIC-FNO** (TMLR 2026, `arXiv:2606.08343`)：前者用无约束离散跨场谱权重混合（无稳定性与 Kreiss 瞬态界），后者用对角乘子 + 秩一投影配显式步进（计算开销大且在输运主导流场掉精）。

- **从公式与失效切片中独立揪出的三难裂缝（Trilemma）**：
  对于耦合 $C$-场双曲-抛物 PDE $\partial_t \mathbf{u} = \mathcal{L}\mathbf{u} + \mathcal{N}(\mathbf{u})$（如浅水波 $(h,u,v)$、可压流体 $(\rho,p,v_x,v_y)$、耦合反应扩散 $(A,B)$），每个波数 $\mathbf{k}$ 上的真实线性符号 $L_{\mathbf{k}} \in \mathbb{C}^{C\times C}$ 具有两大关键结构：
  1. **强非对角跨场波耦合**：例如线性浅水波 $L_{\mathbf{k}} = -i\begin{pmatrix}0 & H_0 k_x & H_0 k_y \\ g k_x & 0 & 0 \\ g k_y & 0 & 0\end{pmatrix}$ 对角元恒为 $0$！`SGNO` 的通道对角乘子 $|m_{\mathbf{k},c}|\le 1$ 根本无法表达跨场重力波/声波/剪切耦合；
  2. **欧氏 $\ell_2$ 下的物理非正规性（Anisotropic Energy Metric $M_{\mathbf{k}} \neq I$）**：不同物理场能量权重不等（如势能 $\frac{1}{2}gh^2$ vs 动能 $\frac{1}{2}H_0(u^2+v^2)$），因此 $L_{\mathbf{k}}$ 在欧氏 $\ell_2$ 下**必然非正规**（$L_{\mathbf{k}}L_{\mathbf{k}}^* \neq L_{\mathbf{k}}^* L_{\mathbf{k}}$），其精确守恒仅在**对称正定（SPD）Friedrichs 对称化能量度量 $M_{\mathbf{k}} \succ 0$** 下成立（$M_{\mathbf{k}}L_{\mathbf{k}} + L_{\mathbf{k}}^*M_{\mathbf{k}} = -2 R_{\mathbf{k}} \preceq 0$）。由此造成三派全面失守：
     - **对角派（`SGNO` / `SSNO`）**：盲视非对角跨场波传播；
     - **无约束矩阵派（`Coupled-FNO` / `Matrix-ETD`）**：遭受非正规 Kreiss 瞬态放大（$\|E_{\mathbf{k}}^n\|_2 \gg 1$）与特征值越界爆炸；
     - **欧氏截断/正规惩罚派（`SSP` / 欧氏谱范数裁剪 $\|E_{\mathbf{k}}\|_2 \le 1$）**：把合法的势能↔动能欧氏振荡（真守恒传播子满足 $\|e^{\Delta t L_{\mathbf{k}}}\|_2 = \sqrt{\kappa(M_{\mathbf{k}})} > 1$！）误杀为不稳定并**强行过阻尼**！

---

### 1.2 核心机制与严格数学性质（FP32 `allow_tf32=False` 精确可微实现）

1. **Cholesky 因子化学习 Friedrichs 能量度量 $M_{\mathbf{k}} \succ 0$（免 `eigh` 奇异反传）**：
   对每个活跃波数 $\mathbf{k}$（对 `rfft2` 自共轭的 DC/Nyquist 模态强制实矩阵），学习实下三角度量因子 $P_{\mathbf{k}} \in \mathbb{R}^{C \times C}$（对角元 $\text{diag}(P_{\mathbf{k}}) = \text{softplus}(\alpha_{\mathbf{k}}) + \epsilon_{\min}$，$\epsilon_{\min}=10^{-2}$，并软限条件数 $\kappa_2(P_{\mathbf{k}}) \le \kappa_{\max}$），定义物理能量度量：
   $$M_{\mathbf{k}} \triangleq P_{\mathbf{k}}^T P_{\mathbf{k}} \succ 0, \qquad \|\hat{\mathbf{u}}_{\mathbf{k}}\|_{M_{\mathbf{k}}}^2 = \|P_{\mathbf{k}}\hat{\mathbf{u}}_{\mathbf{k}}\|_2^2$$
2. **能量坐标下的反厄米波耦合 − 半正定耗散生成元（含可选状态条件化调制）**：
   $$\tilde{L}_{\mathbf{k}}(u_t) \triangleq \underbrace{\big(A_{\mathbf{k}} - A_{\mathbf{k}}^*\big) + \Delta\tilde{J}_{\mathbf{k}}(u_t)}_{\tilde{J}_{\mathbf{k}}(u_t) = -\tilde{J}_{\mathbf{k}}(u_t)^* \text{（能量守恒跨场波/平流）}} - \underbrace{\big(B_{\mathbf{k}} B_{\mathbf{k}}^* + \Delta\tilde{R}_{\mathbf{k}}(u_t)\big)}_{\tilde{R}_{\mathbf{k}}(u_t) \succeq 0 \text{（物理耗散）}}, \qquad L_{\mathbf{k}}(u_t) = P_{\mathbf{k}}^{-1}\tilde{L}_{\mathbf{k}}(u_t)P_{\mathbf{k}}$$
   其中状态条件化分支由全局场不变量 $[\text{mean}(u_t), \text{std}(u_t), \text{RMS}(\nabla u_t)]$ 经零初始化轻量 MLP 输出严格保持反厄米/半正定结构的调制项（并在 Table 2 中做 Static vs State-Conditioned 析因消融）。
3. **无奇异点分块矩阵指数一次同步求 $\exp$ 与 $\phi_1$-ETD（Al-Mohy & Higham 恒等式）**：
   严禁通过求逆 $Z^{-1}(e^Z-I)$ 算 $\phi_1$（在 $\mathbf{k}=0$ 或守恒模态处 `0/0` 爆 `NaN`）。将 $Z = \Delta t \tilde{L}_{\mathbf{k}} \in \mathbb{C}^{C\times C}$ 映射为实分块矩阵 $\tilde{Z}_{\mathbb{R}} \in \mathbb{R}^{2C\times 2C}$，对 $(4C)\times(4C)$ 上三角分块矩阵执行**单次批量 `torch.linalg.matrix_exp`**（$C=4$ 仅 $16\times 16$ 实 FP32 矩阵，单步耗时 $<0.2\text{ ms}$）：
   $$\exp\!\begin{pmatrix}\Delta t\tilde{L}_{\mathbf{k}} & I_C \\ 0 & 0\end{pmatrix} = \begin{pmatrix}\exp(\Delta t\tilde{L}_{\mathbf{k}}) & \phi_1(\Delta t\tilde{L}_{\mathbf{k}}) \\ 0 & I_C\end{pmatrix}$$
   单步 ETD 推演更新为（非线性残差 $\mathcal{N}_\theta$ 为标准 4 层 FNO-2D，末层零初始化；$(P_{\mathbf{k}}, \tilde{J}_{\mathbf{k}}, \tilde{R}_{\mathbf{k}})$ 支持多场耦合 DMD 闭式初始化 + 端到端联合微调）：
   $$\hat{\mathbf{u}}_{t+1}(\mathbf{k}) = P_{\mathbf{k}}^{-1}\Big[\exp(\Delta t\tilde{L}_{\mathbf{k}}(u_t))\,P_{\mathbf{k}}\hat{\mathbf{u}}_t(\mathbf{k}) + \phi_1(\Delta t\tilde{L}_{\mathbf{k}}(u_t))\,P_{\mathbf{k}}\widehat{\mathcal{N}_\theta(u_t)}(\mathbf{k})\Big]$$
4. **两条严格定理与精确嵌套谱系**：
   - **Theorem 1（精确能量压缩 + 非正规 Kreiss 统一上界）**：对任意 $\mathbf{k}$、任意状态 $u_t$ 及 $\Delta t \ge 0$，由 Lumer-Phillips 定理与 Bochner 积分不等式：
     $$\|E_{\mathbf{k}}(u_t)\|_{M_{\mathbf{k}}} \le 1,\qquad \|\Phi_{1,\mathbf{k}}(u_t)\|_{M_{\mathbf{k}}} \le 1,\qquad \sup_{n \ge 1}\big\|E_{\mathbf{k}}^n\big\|_2 \le \kappa_2(P_{\mathbf{k}}) = \sqrt{\kappa_2(M_{\mathbf{k}})}$$
     且当 $\tilde{R}_{\mathbf{k}}=0$ 时能量严格守恒（$\|E_{\mathbf{k}}^n \hat{\mathbf{u}}_0\|_{M_{\mathbf{k}}} \equiv \|\hat{\mathbf{u}}_0\|_{M_{\mathbf{k}}}$），同时允许欧氏范数无阻尼地真实振荡至 $\sqrt{\kappa_2(M_{\mathbf{k}})}$！
   - **Theorem 2（严格退化嵌套）**：① $C=1, M_{\mathbf{k}}=1$ 严格退化为 **`SGNO`** (`arXiv:2602.18801`)；② 令 $P_{\mathbf{k}}=I_C$ 严格退化为 **欧氏截断矩阵 ETD**；③ 取消反厄米−半正定约束退化为 **无约束矩阵 ETD / Coupled-FNO**。

---

### 1.3 公开基准（≤2 套，已实核 Colab G4/L4 可直接下载/生成）与数值公平红线

| 基准 | 任务与耦合场数 $C$ | 分辨率 & 步长 $T$ | 边界条件 & 统一处理 | Colab G4/L4 获取方式 & 大小 |
|---|---|---|---|---|
| **基准 1（主力真实物理多场）**：**The Well**（Polymathic AI, NeurIPS 2024） | `turbulent_radiative_layer_2D`：<br>**4 强耦合场** $(\rho, p, v_x, v_y)$，Kelvin-Helmholtz 非正规剪切 + 辐射冷却 | `384 × 128`（Stage-0a 快速探针可同步跑 `192 × 64` 下采样，Stage-0b/Tier-1 跑全分辨率），**$T=101$**（测试 50–90 步自回归） | $x$ 周期，$y$ 零梯度 Neumann → **全对比臂统一采用精确 $y$-轴偶延拓镜像填充（等价 DCT）**，零边界伪影 | `pip install the_well` 或 HF `polymathic-ai/the_well` 直接下载，仅 **6.9 GB**（90 条官方互斥 train/valid/test 轨迹） |
| **基准 2（正交周期多场长程）**：**APEBench 2D Coupled**（Koehler et al., NeurIPS 2024，`SGNO` 同源套件） | ① `2d_phy_burgers`（2 耦合速度场 $u_x, u_y$）<br>② `2d_phy_gs`（2 耦合非对称扩散反应场 $A, B$，$D_A = 2 D_B$） | `64 × 64`（Stage-0）& `128 × 128`（Confirm），训练 50 步、测试 **$T=200$ 步**（严格避开已饱和 1D KS） | 双周期（Periodic），原生适配 `rfft2` | `pip install apebench`，**0 GB 下载**，Colab GPU 秒级确定性生成（`probe_seeds=[0,1,2]` 与 `holdout_seeds=[100..104]` 严格互斥） |

- **数值与公平硬规**：全程强制 `torch.float32` 且 `torch.backends.cuda.matmul.allow_tf32 = False`、`torch.backends.cudnn.allow_tf32 = False`；全臂同一物理 GPU、同总参数量（误差 $\le \pm 2\%$）、同 FNO-2D 残差骨干、同优化器与 LR 调度、同仅训练集统计量归一化（严禁 `t=0` 或测试集统计泄漏）。

---

### 1.4 Stage-0a 显微镜探针 + 最毒 Veto-1 平凡基线 + Stage-0b 最小原型实验合同

#### A. 最毒 Veto-1 平凡基线（必须正面死磕，绝不漏配）
1. **Veto-1A：`Z-Scored Euclidean-Clamped Matrix-ETD`（3 行代码最毒对手）**——先对所有通道做训练集 z-score 标准化，然后固定 $P_{\mathbf{k}} \equiv I_C$（在标准化坐标下做反厄米−半正定矩阵 ETD，强制 $\|E_{\mathbf{k}}\|_2 \le 1$）。专门检验：“你学的 Friedrichs 能量度量 $M_{\mathbf{k}}$ 是不是只是普通 z-score 标准化换了个马甲？”（数学上当能量跨波数分布不均、存在场间协方差或初始能量非均分时，z-score 仍非正规、欧氏截断必过阻尼！）
2. **Veto-1B：`Learned Global-Diagonal Metric-ETD`（5 行代码次毒对手）**——令 $P_{\mathbf{k}} \equiv \text{diag}(p_1,\dots,p_C)$ 全局共享、无波数依赖、无非对角耦合。专门剥离**“按波数 $\mathbf{k}$ 自适应 + 全 Cholesky 非对角耦合 $P_{\mathbf{k}}$”**相对简单全局通道缩放的独立净增益！
3. **同赛道顶会强基线**：`FNO-2D`、`FNO-2D + Pushforward`、`SGNO`（通道对角 `2602.18801`）、`SSP-Normality`（欧氏正规惩罚 `2605.10154`）、`Unconstrained Coupled Matrix-ETD`（无稳定性约束矩阵 ETD）。

#### B. Stage-0a 显微镜探针（总预算 `~1.0–1.5 GPUh`，单卡 Colab L4/G4 或 4090D）
- **Part 1 — 5 分钟解析非正规波显微镜（= Fig. 1 核心铁证）**：
  - 构造解析可解的 2D 线性耦合浅水波方程（3 场 $(h, u, v)$，$64\times 64$ 周期网格，重力-水深比 $g/H_0 = 10 \Rightarrow M^\star = \text{diag}(10, 1, 1)$，$\sqrt{\kappa(M^\star)} = 3.162$；并设**势能偏置初态**使训练集经验方差比 $\sigma_u^2/\sigma_h^2 \neq g/H_0$，一针戳穿 z-score 假说！）。
  - 训练 1-step 预测（200 步测试推演），正面对比 5 臂：`SGNO (diagonal)`、`Unconstrained Matrix-ETD`、`SSP-Normality`、`Veto-1A Z-Scored Euclidean-Clamped Matrix-ETD`、`FME-NO`。
  - **Stage-0a.1 硬门槛**：`FME-NO` 在 $T=200$ 步上必须实现 ① 恢复度量比 $M_{hh}/M_{uu}$ 误差 $<10\%$；② $T=200$ nRMSE 比 `Veto-1A (Z-Scored Euclidean-Clamped)` **低 $\ge 5\times$** 且物理总能量漂移 $<1\%$（而 `SGNO` 丢失跨场波、`Veto-1A`/`SSP` 显著过阻尼衰减）。未达标直接 `STOP`。
- **Part 2 — 公开基准余量摸底（防 `NV103-02` 饱和陷阱）**：
  - 在 `APEBench 2D`（`2d_phy_burgers` + `2d_phy_gs`，`probe_seeds=[0,1,2]`，$T_{\text{test}}=200$）与 `The Well: turbulent_radiative_layer_2D`（`192×64` 快速探测，官方 val 集，$T_{\text{rollout}}=80$）上跑 `FNO-2D + Pushforward`、`SGNO (diagonal)` 与 `Veto-1A`。
  - **Stage-0a.2 硬门槛**：最强基线在长程窗口上的 `GMean` nRMSE 必须仍存在清晰可改进余量（`GMean nRMSE >= 0.08`，非饱和区），且实测 `FME-NO` 前向/反向无 `NaN`、FP32 单步推理延迟 $\le 1.25\times$ `FNO-2D`。

#### C. Stage-0b 最小原型决斗（总预算 `~1.5–2.5 GPUh`，同卡同 `probe_seeds`）
- 在 `The Well: turbulent_radiative_layer_2D`（全分辨率 `384×128`，官方 train/valid 划分）与 `APEBench 2D`（`2d_phy_burgers` + `2d_phy_gs`，`probe_seeds=[0,1,2]`）上，严格匹配总参数量、训练步数与 FP32 精度，跑齐 7 臂对照（`FNO+Pushforward`、`SGNO`、`SSP-Normality`、`Unconstrained Matrix-ETD`、`Veto-1A`、`Veto-1B`、`FME-NO` [Static + State-Conditioned]）。
- **Stage-0b 通过 / 止损硬门槛**：
  - **PASS（进 Tier-1/多 seed Confirm）**：`FME-NO` 在两个公开基准的至少主力基准 + 至少 1 个 APEBench 2D 任务上，相对**全部基线（含最毒 Veto-1A/1B）**取得 **`≥ 10%`（目标 `≥ 20%`）的长程 `GMean` nRMSE 相对降幅**，且在第二正交轴（能量谱 $E(k)$ 失真 / 加权相位误差 / 有效预测时间 `VPT@0.8`）同步改善，单步推理耗时 $\le 1.25\times$ `FNO-2D`。
  - **PIVOT / EXPLORE 备选**：若 `FME-NO` 显著击败 `SGNO / Unconstrained / Veto-1A` 但与 `Veto-1B (Global-Diagonal)` 在某任务接近，则进一步检验**块耦合隐层扩展**（把 $4\times 4$ Friedrichs-Metric 指数生成元嵌入 FNO 中间隐藏层 $W = G\times 4$ 块对角通道，使其同时覆盖标量 2D 湍流如 2D Kolmogorov Flow $Re=1000$）。
  - **HARD STOP**：若 `FME-NO` 在两套公开基准上均无法相对最强基线/Veto-1 取得 $\ge 10\%$ 长程 nRMSE 降幅，直接归档止损，零续训浪费。

---

### 1.5 拟规划正文 5 个核心图表槽位（对齐 ICML 2027 8 页 Main Track 口味）

1. **Fig. 1（机理显微镜与三难破局定调）**：左放 2D 线性耦合浅水波（$g/H_0=10$，非均分初态，$T=200$）四派轨迹/能量对比曲线（`SGNO` 丢波、`Unconstrained` 发散、`Veto-1A/SSP` 欧氏过阻尼 vs `FME-NO` 精确还原 $M^\star$ 并能量守恒）；右画 $L_{\mathbf{k}}=P_{\mathbf{k}}^{-1}(\tilde{J}_{\mathbf{k}}-\tilde{R}_{\mathbf{k}})P_{\mathbf{k}}$ 与单次分块矩阵 $\exp/\phi_1$ 架构流图。
2. **Table 1 & Fig. 2（双公开基准主对决 + 多步外推剪刀差）**：`The Well: turbulent_radiative_layer_2D`（4 场，$T=101$）+ `APEBench 2D`（`2d_phy_burgers` + `2d_phy_gs`，$T=200$）主表（多 seed 均值 ± 95% CI），报 `GMean` nRMSE、后半程误差斜率与 `VPT@0.8`；附图展示随推演步长 $t=1\to 200$ 扩大的剪刀差曲线。
3. **Fig. 3（内部机理直接测量探针 — 杜绝动机与指标脱节）**：三联诊断图——(a) 学得的 Friedrichs 度量条件数 $\kappa(M_{\mathbf{k}})$ 与非对角耦合能随波数 $|\mathbf{k}|$ 的谱分布；(b) 实测非正规瞬态放大 $\sup_{n\le 200}\|E_{\mathbf{k}}^n\|_2$ 与理论界 $\sqrt{\kappa(M_{\mathbf{k}})}$ 对照；(c) 傅里叶振幅误差 vs 加权相位误差拆解及能量谱 $E(k)$ 保真度。
4. **Fig. 4（第二正交轴：精度−推演步长 / 推理延迟 Pareto 前沿）**：展示 `FME-NO` 相比 `FNO`、多步迭代/扩散修正器的单步墙钟毫秒数（严格 FP32 同卡）与长程精度 Pareto 前沿，量化分块 $4C\times 4C$ `matrix_exp` 的极低计算开销（$<15\%$）。
5. **Table 2（严格匹配 2×2 析因与度量阶梯消融）**：在 `turbulent_radiative_layer_2D` + `2d_phy_gs` 上干净剥离：① 度量阶梯（`Diagonal SGNO` → `Veto-1A Z-Score P=I` → `Veto-1B Global-Diag P` → `Full Per-k Cholesky P_k`）；② 生成元结构（无约束 / `SSP` 正规惩罚 / 静态反厄米−半正定 / 状态条件化）；③ 积分器（显式残差 vs 精确矩阵 $\phi_1$-ETD）；④ DMD 初值 vs 随机初值。

---

## 二、第 2 候选预告：`AR103-02`（随时可衔接启动，不依赖 `AR103-01`）

- **暂定方向**：**Breaking Spatiotemporal & Moving-Boundary Shortcuts in Transient Neural PDE Operators**（瞬态/时变边界条件神经算子的相对运动学标架与反对称对流输运）
- **核心裂缝**：承接 **`GraFINS` (ICLR 2027, 3.67)**（仅破稳态恒定来流汽车/血管压力场的原始坐标捷径）与 **`RHMP` (NeurIPS 2026 Spotlight, `arXiv:2608.14556`)**（固定网格上链拓扑 + 对称正定 Hodge 度量难以刻画非自伴强对流输运），直击瞬态时变入流 $\mathbf{u}_{\text{in}}(t)$ 与动边界/旋转参考系下主流神经算子（FNO/Transolver/GNO）暗记全局坐标和静态来流方向的 OOD 崩盘痛点。
- **差异与互补**：与 `AR103-01`（周期/规则域非正规多场谱指数积分器）在问题定义、数学工具和载体上完全正交，待本轮 `AR103-01` 交回总管派单上卡后，立即启动 `AR103-02` 的双路去壳查重与实验合同构建。
