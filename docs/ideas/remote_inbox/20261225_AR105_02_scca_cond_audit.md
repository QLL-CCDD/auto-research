# 远程 Idea 调研与立项合同：`20261225_AR105_02_scca_cond_audit`

- **提交时间**：`2026-12-25 10:00 UTC`
- **战线与编号**：`AR105`（`bench_eval_diag`） · **`AR105-02`**
- **目标会议**：**严格锁定 `ICML 2027` Main Track（非 Position Track！）**
- **ICML 2026 真录用锚定（`search-peers --venue ICML --top 10`）**：**`top-10 mean_sim = 0.252`**（`track=main`，`position_anchors = 0/10`，零 G40/G42 告警；近邻含 ICML 2026 Spotlight `MIRA (ra2t1V4nml)`、`Conditional Coverage Diagnostics for Conformal Prediction (vaApZm6MKM)`、`ConTSG-Bench (Mstzzv2ham)`、`Spectral CIT (nPzckCXmHE)`）
- **参考核心锚点论文**（全数经 G36 官方 arXiv API 核验，严格排除 `arXiv:2612.*` 同期工作）：
  1. `MIRA: A Score for Conditional Distribution Accuracy and Model Comparison`（`arXiv:2605.02014`, ICML 2026 Spotlight, `OpenReview:ra2t1V4nml`）
  2. `Sampling-Based Accuracy Testing of Posterior Estimators for General Inference (TARP)`（`arXiv:2302.03026`, ICML 2023）& `Training Calibrated Conditional Generative Models with a Sample-Only Coverage Loss (TARP-CvM)`（`arXiv:2611.15829`, 2026-11）
  3. `Calibrated Multivariate Distributional Regression with Pre-Rank Regularization`（`arXiv:2601.22895`, AISTATS 2026 Workshop）& `Assessing the calibration of multivariate probabilistic forecasts`（`arXiv:2307.05846`, QJRMS 2024）
  4. `L-C2ST`（`arXiv:2306.03580`, NeurIPS 2023）、`Discriminative Calibration`（`arXiv:2305.14593`, NeurIPS 2023）、`NN-CK2ST`（`arXiv:2407.16550`）、`LADaR / Cal-PIT`（`arXiv:2205.14568`）、`R_HSIC`（`arXiv:2106.00394`, NeurIPS 2021）、`ERT`（ICML 2026, `OpenReview:vaApZm6MKM`）
  5. `Benchmarking Simulation-Based Inference (sbibm)`（`arXiv:2101.04653`, AISTATS 2021）& `Coverage is not enough`（`arXiv:2605.00980`, 2026-05）
- **已核查避坑墓碑与红线边界**：
  - 彻底避开 `AR105-01`（离线 RL Critic 策略倾斜审计，完全正交领域）、`BENCH-04`（具身 WM VLM Position 线）、`CS-FAS`、`BENCH-01/03/05/06/07/08`、`NV40-01`、`NV102-01..07`、`NV7-01/03`、`NV301-01`；
  - **严格零触碰全部红线**：**零地图/导航/迷宫/SLAM**（已落实总管纠偏）、零灵巧手/外设、零 VLA/BC/SFT/action-chunk/flow·diffusion 动作头、零 `3B+` 基模训练、零 RoboDojo/手搓 XML、零人工众包标注。
- **附：原提议 `CN-Logit`（`SAEBench` × `TWIN`）0-GPU 前置止损说明（提请总管拍板归档）**：
  - 经逐行核查 `SAEBench` 原仓 `sparse_probing/main.py` 与 **Chanin (2026-05, `arXiv:2605.18229`, *Are Sparse Autoencoder Benchmarks Reliable?*)** 原文确认：① 近天花板代数上 $\text{logit}(S)-\text{logit}(S_{\text{null}}) \approx -\log(1-\kappa)$ 是经典 1 行 Cohen's $\kappa = (S-S_{\text{null}})/(1-S_{\text{null}})$ 的单调变换，无独立算法机制；② `SAEBench` 稀疏探针已在留出测试集评测，随机文档标签退化为先验常数而非随宽度单调逼近天花板；③ `Chanin (2605.18229)` 已经系统审计了 `SAEBench`（Gemma-2-2B + `SynthSAEBench-16k`），指出 `TPP/SCR` 不可靠与 $k=1$ vs $k=10$ 负相关（$\rho=-0.4$），叠加 `Hewitt & Liang (2019)` / `Voita & Titov (2020)` 与 `aD1zhekGUI` 存在直接撞车。因此果断 0-GPU 止损 `CN-Logit`，切换至 0-GPU 实测与双路查重均通过的 `SCCA`！

---

## 本波头号候选 `AR105-02`：`SCCA` — 超越随机球：样本级条件分布评估的矩塌缩、相关性盲区与条件抵消审计

- **题型与方向**：`低工作量统计/算法诊断 + 有限样本严格有效的新评估协议`（`diagnostic_and_method`） | `Bench & Eval × Conditional Calibration / SBI / Probabilistic Time Series`
- **核心科学问题（1 句大白话）**：为什么以 ICML 2026 Spotlight `MIRA`（`2605.02014`）与 ICML 2023 `TARP`（`2302.03026`）为代表的“无密度随机欧氏球覆盖”评估器，会在严重偏置+过分散模型上打出近乎完美的 $2/3$ 分数、在高维相关性错误（甚至符号反转协方差）下彻底失明、并在 $d_x \neq d_y$ 的异质条件失准下互相抵消；如何在**纯黑盒样本接口（无闭式密度、无辅助神经网络分类器训练）**下，构造同时具备**精确有限样本第一类错误控制（FPR $\le \alpha$）**与**四轴可解释失效诊断**的通用条件分布审计与选型协议？

### 一、G42 具名推翻/修正靶子（≥2 篇已发表论文）与反常识预验尸

1. **靶子 1 — `MIRA`（Sharief et al., ICML 2026 Spotlight, `arXiv:2605.02014`）**：主张通过随机球内概率质量估计算法（Algorithm 1）得到理论目标值为 $2/3$ 的通用条件分布精度与模型比较分数。本文严格证明 `MIRA` 精确塌缩为 `TARP` 秩变量 $U \in [0,1]$ 的单个二次矩 $\text{MIRA}(q) = \frac{1}{2} + \mathbb{E}[U(1-U)] \in [\frac{1}{2}, \frac{3}{4}]$，揭示：① 内层 $y_r$ 采样仅为对闭式 $U(1-U)$ 注入纯蒙特卡洛噪声；② `MIRA` 非严格恰当评分规则，在标准 `[0,1]` 归一化下存在**精确偏置-方差抵消流形**（0-GPU 实测 `D=2`：`Biased(b=1.2, s=1.70)` 获 `MIRA=0.6699, |d|=0.0032`，反超锐利无偏模型 `Near(b=0, s=0.85)` 的 `|d|=0.0145` 达 **4.5×** 并穿越精确 `2/3`！）。
2. **靶子 2 — `TARP`（Lemos et al., ICML 2023, `arXiv:2302.03026`）与各向同性 `TARP-CvM`（Remy et al., `arXiv:2611.15829`）**：默认均匀参考点欧氏球覆盖不仅同样被上述偏置-方差抵消流形击穿（0-GPU 实测 `Biased(b=1.2, s=1.70)` 的全 CDF `TARP-CvM=0.00010`，反超无偏 `Near(b=0, s=0.85)` 的 `0.00121` 达 **12×**！），更在高维下遭受 $O(1/\sqrt{D})$ 相关性盲区（`SpikedRank2_D64` 上 `TARP-CvM=0.00001`，`SignFlip_D32` 上 `0.00004`，完全失明）。
3. **靶子 3 — `Random-1D Projected SBC`（`MIRA` Appx E.3.5）与 `Predictive-Covariance PCA Pre-Rank`（Laajil et al., `arXiv:2601.22895`）**：随机 1D 投影在局部/稀疏相关性错误上以 $O(1/\sqrt{D})$ 退化（`AR(1)` $D=128$ 弱于差分对比 **1,230×**，`SpikedRank2_D64` 弱于 `SCCA` **44×**）；而 `Predictive-PCA` 沿候选模型预测协方差 $\Sigma_q$ 的特征向量投影，在所有各向同性/分解式预测器（$\Sigma_q = I_D$，如 `PatchTST`、`DeepAR-diag`、均值场 VI）下特征基彻底简并而失效。
- **反常识预验尸（`premortem_triviality`）**：本课题绝非“Energy Score 在高维对相关性迟钝”的旧闻复述，也非“把预测做个 PCA”的平凡拼接——① 精确证明 `MIRA = 1/2 + E[U(1-U)]` 并构造实证流形证明连全 CDF `TARP-CvM` 也会在偏置-方差抵消下把 $1.2\sigma$ 偏置模型排在锐利无偏模型前 12×；② 揭示 `Predictive-PCA (2601.22895)` 在分解式模型下的简并盲区，改为在互斥折上提取**标准化残差协方差的均值偏置 + 极值双端特征向量 + 4 阶峭度方向**（`SpikedRank2_D64` 强出 `TARP-CvM` **2,974×**，隐式双峰等协方差反例以 $p=4.7\times 10^{-10}$ 检出），且**无需高斯假设**即保有留出折严格有限样本 Uniform 零分布；③ 实证揭穿“直接拼合双折交叉拟合 PIT”会把 $D=32$ 零效应误报率从 `5.0%` 吹胀至 **`12.0%`**（违反 G27），用无分布假设折级聚合与无分类器 Legendre-HSIC 彻底根治。

### 二、上游工作谱系与四项理论/实证发现（均已完成 `g2` 0-GPU 数值验证）

1. **定理 1（`MIRA` 精确二次矩塌缩）**：对任意 $x$-边缘 `TARP` 覆盖曲线 $\text{ECP}(\alpha) = \mathbb{P}(U \le \alpha)$，随采样数 $N\to\infty$，有精确恒等式：
   $$\text{MIRA}(q) = \frac{1}{2} + \int_0^1 (2u-1)\,\text{ECP}(u)\,du = \frac{1}{2} + \mathbb{E}[U(1-U)] \in \left[\frac{1}{2}, \frac{3}{4}\right].$$
   0-GPU 实测（`D=2, L=2000, N=200`）：`MIRA_alg1 = 0.6502` vs `0.5 + E[U(1-U)] = 0.6527`，验证算法 1 仅是单二次矩的带噪蒙特卡洛估计。
2. **定理 2（各向同性随机球的偏置-方差抵消流形）**：在 `MIRA` 官方 `[0,1]` 坐标归一化下，球心 $c \sim \text{Unif}[0,1]^D$ 对所有方向取平均，导致系统偏置 $b$ 与方差膨胀 $s>1$ 在径向距离秩 $U$ 上精确抵消。0-GPU 实测（`D=2, L=2000, N=200`）：
   - `True (b=0, s=1.00)`: `MIRA=0.6638 (|d|=0.0029)`, `TARP-CvM=0.00005`, `SCCA-Bias=0.00014`
   - `Near (b=0, s=0.85)`: `MIRA=0.6521 (|d|=0.0145)`, `TARP-CvM=0.00121`, `SCCA-Bias=0.00087`
   - **`Bias2 (b=1.2, s=1.70)`**: **`MIRA=0.6699 (|d|=0.0032)`**, **`TARP-CvM=0.00010`**, **`SCCA-Bias=0.11525`（比 `TARP-CvM` 强 1,152×，且比最强单坐标 PIT `0.06858` 再强 1.68×！）**
3. **定理 3（高维相关性盲区、预测协方差 PCA 简并、与 4 阶隐式双峰盲区）**：0-GPU 实测（`L=1200, N=150`）：
   - `SpikedRank2_D64`（零边缘误差、无时序、分解模型 $q=\mathcal{N}(0,I)$）：`MIRA|d|=0.0004`, `TARP-CvM=0.00001`, `qW-TARP=0.00001`, `CoordMax=0.00080`, `Rand1DMax=0.00068` $\to$ **`SCCA-Spec=0.02974`（2,974× 强于 TARP/qW-TARP，44× 强于 Rand1D！）**
   - `SignFlip_D32`（$\rho=+0.85$ vs $-0.85$）：`TARP-CvM=0.00004` $\to$ **`SCCA-Spec=0.06274`（1,568×！）**
   - `AR1_Permuted_D64`（打乱坐标顺序的 AR(1)）：`TARP-CvM=0.00154` $\to$ **`SCCA-Spec=0.04145`（27×！）**
   - `BimodalMatchedCov_D8`（沿隐藏稠密方向的精确等均值/等协方差双峰分布）：`MIRA / TARP / qW-TARP / 2阶PCA` 全部失明 $\to$ **4 阶峭度对比 `SCCA-Kurt` 以 `CvM=5.254, p=4.74e-10` 瞬间捕获！**
4. **定理 4（$d_x \neq d_y$ 条件抵消与交叉拟合拼合误报膨胀）**：
   - 0-GPU 实测（`dx=8, dy=4, L=1000`，半区 $x_0>0$ 过自信 $s=0.48$、半区 $x_0\le 0$ 欠自信 $s=2.2$）：`MIRA=0.6571 (|d|=0.0096)`、`CvM_marg=0.00280` 失效，而 **Legendre-HSIC($X, \psi_2(U)$)** 置换检验达 $p=0.0050$（200 置换下界）。
   - 0-GPU G27 零效应 300 次蒙特卡洛（`D=32, L=400, α=0.05`）：**朴素双折拼合 `naive-pooled FPR = 36/300 (12.0%)`**（因折间交换性耦合吹胀 2.4×！），而单折/折级 Bonferroni 守住名义边界（`single-split=5.3%`, `2fold-Bonf=6.0%`，SE=1.26%，理论严格 $\le \alpha$）。

### 三、核心机制（`SCCA`，全局锁单一身份，严守 G29 & G30）

给定 $L$ 组纯样本四元组 $\{(x_i, y_i^*, \{y_{i,j}\}_{j=1}^N)\}_{i=1}^L$（$x \in \mathbb{R}^{d_x}, y \in \mathbb{R}^D$，**无需密度、无需训练辅助神经网络分类器**）：
1. **严格防泄漏双折切分（G29）**：对 `sbibm` 按独立仿真样本 ID 随机 2 折切分；对多元时间序列（`ETT/Weather/Exchange`）**按连续不重叠时间块切分并在折间保留 $\ge H$（预测视野）缓冲带**，杜绝滑窗自相关泄漏。
2. **锁定四通道交叉拟合对比字典 $\mathcal{V}^{(f)}$（显式声明固定常数，严守 G30，禁称“零超参”）**：在拟合折 $\mathcal{D}_{\text{fit}}^{(f)}$ 上用候选模型样本计算池化岭收缩白化矩阵 $\hat\Sigma_q = \frac{1}{|\mathcal{D}_{\text{fit}}|N}\sum_{i,j}(y_{i,j}-\hat\mu_{q,i})(y_{i,j}-\hat\mu_{q,i})^\top + \lambda I_D$（标准化坐标下锁定 $\lambda=10^{-2}$），得标准化残差 $z_i = \hat\Sigma_q^{-1/2}(y_i^* - \hat\mu_{q,i})$，提取：
   - **通道 1（1 阶均值偏置轴）**：$v_{\text{bias}} = \bar{z}_{\text{fit}}/\|\bar{z}_{\text{fit}}\|$（彻底击破各向同性偏置-方差抵消）；
   - **通道 2（2 阶残差协方差谱轴）**：残差二阶矩 $\hat C_z = \frac{1}{|\mathcal{D}_{\text{fit}}|}\sum z_i z_i^\top$ 的最大 $K=2$（欠分散/漏相关）与最小 $K=2$（过分散/反相关）特征向量（即便 $\Sigma_q = I_D$ 仍精准定位误差子空间）；
   - **通道 3（4 阶非高斯峭度轴）**：在 $\hat C_z$-白化残差上运行固定 4 重启×25 步 1-unit FastICA 峭度迭代得到 $v_{\text{kurt}}$（捕获等均值等协方差下的隐式偏态/双峰）；
   - **通道 4（径向壳与领域原生护栏）**：固定 `q-Whitened TARP-CvM`（捕获同心球壳等无 1D 投影信号的纯径向失准），并在有序时间序列套件上额外附带固定 1 阶时间差分对比 $y_{t+1}-y_t$。
3. **留出折精确有限样本有符号 1D PIT**：在严格互斥的评估折 $\mathcal{D}_{\text{eval}}^{(f)}$ 上，对每条对比轴 $v \in \mathcal{V}^{(f)}$ 计算随机破平局秩 $U_{i,v}^{(f)} = \frac{R_{<} + \xi(R_{=}+1)}{N+1} \in (0,1)$。在 $H_0: q=p$ 下，条件于 $(x_i, \mathcal{D}_{\text{fit}}^{(f)})$，**无需任何高斯假设**即严格服从精确连续 $\text{Uniform}(0,1)$！
4. **无分类器正交 Legendre-HSIC 条件独立性审计（显式区分于 3 变量 CIT）**：沿用 Neyman (1937) / Bröcker (2021) 的正交 Legendre-PIT 基 $\psi_1(u)=\sqrt{12}(u-\frac{1}{2})$（条件偏置）与 $\psi_2(u)=\sqrt{5}(6u(u-1)+1)$（条件方差/置信度）——诚实声明 Legendre 基与 `R_HSIC (2106.00394)` 的先驱渊源，明确声明此处检验的是 **2 变量独立性 $U \perp\!\!\!\perp X$** 而非 3 变量条件独立检验（区别于 ICML 2026 `nPzckCXmHE` / `vUMdIyTs9c`）——采用 RBF 中位带宽与 $B=500$ 次置换（时间序列用块置换）分别输出条件偏置与条件分散的 $p$ 值，适用于任意 $d_x \neq d_y$！
5. **无分布假设折级聚合与四轴诊断评分卡**：
   - **严格假设检验**：单折内对多通道作 Bonferroni，双折间用分布无关折级 Bonferroni $p_{\text{SCCA}} = \min(1, 2\min(p^{(0)}, p^{(1)}))$（或 e-value 均值 $\bar e = \frac{1}{2}(e^{(0)}+e^{(1)})$），严格保证有限样本 $\text{FPR} \le \alpha$；
   - **模型选型排序**：输出四轴归一化失准向量与综合审计分 $S_{\text{SCCA}} = \max_{c \in \{\text{bias,spec,kurt,rad,x-cond}\}} \bar T_c$（或 $-\log p_{\text{SCCA}}$），按越小越优排序候选模型/检查点。

### 四、拟规划正文 5 个核心图表槽位（严格对齐 ICML 2027 Main Track）

1. **Fig. 1（四重盲区定调图，理论+受控显微镜）**：四联图直观展示 `MIRA / TARP-CvM / Predictive-PCA / Rand1D-SBC` 与 `SCCA` 在四类规范失效下的信号对比：① 偏置-方差抵消等高线（标出 `MIRA=2/3` 与 `TARP-CvM≈0` 盲流形）；② 高维 $D \in [4, 192]$ 相关盲区标度律（`SpikedRank2` & `AR(1)`）；③ 等均值等协方差隐式双峰；④ $d_x \neq d_y$ 条件抵消与双折拼合误报膨胀对比。
2. **Table 1（主对比套件 1：`sbibm` 真实 SBI 神经网络后验审计与模型选型）**：在 `sbibm`（`SLCP`, `Two Moons`, `Gaussian Mixture`, `Lotka-Volterra`, `Gaussian Linear Uniform`）上训练真实 `NPE-MAF / NPE-NSF / MDN / Deep-Ensemble` 检查点池（含过拟合/欠训练/架构失配/分解式变体），对比 `SCCA` 与全部样本/预秩/分类器基线（`MIRA`, `TARP-ECP`, `TARP-CvM`, `Predictive-PCA (2601.22895)`, `Allen Pre-Ranks (2307.05846)`, `PQMass`, `L-C2ST`, `Discriminative Cal.`, `NN-CK2ST`, `LADaR`, `Energy/Variogram`）的 **$\alpha=0.05$ 检出功效（TPR）**、**G27 零漂移 FPR** 及 **相对真实 MCMC 后验 C2ST-Oracle 的模型选型 Spearman $\rho$ / Top-1 Regret**。
3. **Table 2 / Fig. 2（主对比套件 2：多元概率时间序列预测 `ETT / Weather / Exchange`）**：评测真实 `DeepAR`（对角 vs 低秩协方差）、`PatchTST-Prob`（分解式）、`DLinear-Prob`、`Temporal Transformer-LR`（视野 $H \in \{24, 96\}$，总维 $D = C \times H$ 最高至数百维），证明 `MIRA/TARP/Predictive-PCA` 在分解式高维预测器上系统性漏检跨变量/跨步相关性崩塌并错误倒排模型，而 `SCCA`（严守时间块切分与缓冲带 $\ge H$）精准检出并对齐真联合对数似然/多步轨迹精度。
4. **Fig. 3（内部机制与四轴可解释失效解剖）**：在真实 `sbibm` 与 `Weather/ETT` 失败模型上，展示 `SCCA` 四轴诊断雷达/热图与提取出的主导残差特征向量（可视化具体哪几个参数耦合或哪几个时间滞后/通道对失准、以及 $X$-条件 Legendre-HSIC $\psi_1$ vs $\psi_2$ 精准定位偏置与过自信区域），对比黑盒 `L-C2ST / NN-CK2ST` 的样本复杂度曲线（$L \in \{100, 250, 500, 1000, 2000\}$）。
5. **Table 3（精简刀口消融 + G27/G37 严格校准审计表）**：在代表任务（`sbibm SLCP` + `ETTh1`）上消融 4 个核心部件（① 残差协方差特征向量 vs 预测协方差 PCA `2601.22895` vs 随机投影；② 去掉 4 阶峭度轴对 `Two Moons/SLCP` 的影响；③ 去掉 Legendre-HSIC 轴对异质条件失准的影响；④ 折级聚合 vs 朴素双折拼合的 G27/G37 FPR 对比；以及 $K_{\text{eig}} \in \{1,2,4\}$ 与 $\lambda \in \{10^{-3},10^{-2},10^{-1}\}$ 稳健性）。

---

### 五、精确可执行的 Stage-0a & Stage-0b 实验合同（供总管派发独立实验对话）

> **全局硬约束（G1–G37 / G42–G43）**：
> - **精度与硬件（G12）**：严格 `torch.float32`（显式设 `allow_tf32 = False`）；同一实验全对比臂必须跑在**同一张物理 GPU** 上（Colab L4/T4 或 4090D）；原子写无 BOM UTF-8 JSON；严禁删生成 JSON 的 `.py` 脚本（G35）。
> - **防泄漏与样本独立（G5/G6/G29）**：`probe_seeds = [0, 1]` 与 `holdout_seeds = [101, 202, 303]` 严格互斥；时间序列全部折切分与块 Bootstrap CI 严格使用**非重叠连续时间块 + 缓冲间隔 $\ge H$**，严禁随机滑窗切分！
> - **红线严守**：零地图/导航/迷宫、零 VLA/BC/SFT/flow·diffusion 动作头、零 3B+ 基模。

#### Stage-0a：G27 零效应严格校准 + 四大规范反例 + G37 孪生校准（~0.2–0.4 GPUh / 纯 CPU+GPU 几分钟）

1. **实验 A1 — G27 零效应负对照（跨维度 $D \in \{2, 8, 32, 128\}$ × $L \in \{300, 600, 1200\}$ × 500 次 MC）**：
   - 在完全校准的 $q=p$（含高斯、重尾 Student-$t_5$、双峰混合三种非高斯真分布）上，验证 `SCCA`（折级 Bonferroni 与 e-value 聚合）实测 FPR $\le 5.0\%$（95% Wilson 上界 $\le 8.0\%$），并同表实证朴素双折拼合在 $D \ge 32$ 触发 FPR 膨胀（$>10\%$）。
2. **实验 A2 — 四大规范失效反例（同场对决全基线）**：
   - ① **偏置-方差抵消流形**（$D \in \{2, 8\}$, `Biased(b=1.2, s=1.70)` vs `Near(b=0, s=0.85)`）；
   - ② **高维无序相关性失配**（`SpikedRank2` $D \in \{16, 64\}$, `SignFlip` $D=32$, `AR1_Permuted` $D=64$，零边缘误差）；
   - ③ **等均值等协方差隐式双峰**（`BimodalMatchedCov` $D=8$）；
   - ④ **$d_x \neq d_y$ 条件抵消**（$d_x=8, d_y=4$，正负半空间偏置/分散对消，额外接入 `ERT (vaApZm6MKM)`、`R_HSIC (2106.00394)`、`LADaR (2205.14568)`、`L-C2ST`、`NN-CK2ST`）。
3. **实验 A3 — G37 有限样本孪生正对照**：将真后验同分布切半为孪生样本，校验双侧零漂移与校准放行标志 `g37_release_ok = true`。
- **Stage-0a 硬通过 / 止损门槛**：
  - **PASS**：A1 全维度全非高斯分布 FPR $\le 5\%$（95% UB $\le 8\%$）；A2 四大反例平均检出功效较 `MIRA`、`TARP-CvM`、`Predictive-PCA (2601.22895)`、`Rand1D-SBC` 均领先 **$\ge +30\text{ pp}$**（$\alpha=0.05$）；A3 通过 G37。
  - **STOP**：任一条未达标 $\implies$ 0.4 GPUh 内立即止损！

#### Stage-0b：真实 `sbibm` 与 `ETTh1/Weather` 神经网络模型实测 + 最毒 `Veto-1` 基线对决（~1.5–2.5 GPUh）

1. **两套公开基准载体（严格 $\le 2$ 套件，零迷宫/零禁区）**：
   - **套件 1（`sbibm` 科学仿真推断）**：选取 3 个机理差异化任务——`SLCP`（5D 复杂多峰+强相关参数后验）、`Two Moons`（2D 非线性双月双峰）、`Gaussian Linear Uniform`（10D 高维截断相关后验）；用官方 `sbi` / PyTorch FP32 训练每任务 12–16 个真实模型检查点池（`NPE-MAF`, `NPE-NSF`, `MDN`, `Factorized-Gaussian NPE`, 不同训练预算 $1\text{k}/5\text{k}/10\text{k}$ 与过拟合/温度失准变体），并以 `sbibm` 官方精确 MCMC/参考后验计算 Ground-Truth `C2ST-Oracle` 作为真值金标！
   - **套件 2（多元概率时间序列预测）**：选取 `ETTh1`（7 通道 × 视野 $H=24 \implies D=168$）与 `Weather`（21 通道 × $H=12 \implies D=252$）；训练真实 `DeepAR-Diag`（分解式）、`DeepAR-LowRank`（相关协方差）、`PatchTST-Prob`、`DLinear-Prob`、`Temporal Transformer-LR`（多检查点 + 温度缩放池，共 12–16 个真实模型），以留出真实多元联合对数似然与多步轨迹误差作真值参考，并严守**非重叠连续时间块切分 + 缓冲 $\ge H$**。
2. **全量最毒 `Veto-1` 平凡与强基线（同卡同数据同切分全披露，G4/G8/G30）**：
   - `MIRA` (`2605.02014`)、`TARP-ECP` (`2302.03026`)、`TARP-CvM` (`2611.15829`)、`q-Whitened TARP-CvM`；
   - `Signed Coordinate-Only PIT CvM`、`Random-1D Projected SBC` (`MIRA` Appx E.3.5)；
   - **`Predictive-Covariance PCA Pre-Rank` (`Laajil et al. 2601.22895`)**（最尖锐近邻必测！）、`Allen et al. Hand-Crafted Pre-Ranks` (`2307.05846`)、`PQMass` (`2402.04355`)；
   - `Energy Score`、`Variogram Score (p=0.5)`（仅作相对选型轴参考，并诚实标注无单模型 $p$ 值）；
   - **`L-C2ST` (`2306.03580`)**、**`Discriminative Calibration` (`2305.14593`)**、**`NN-CK2ST` (`2407.16550`)**、**`LADaR/Cal-PIT` (`2205.14568`)**（含小样本 $L \in \{200, 500, 1000\}$ 功效与运行开销对比）。
- **Stage-0b 硬通过 / 止损门槛**：
  - **PASS（进 Tier-1 全套件 5-seed 扩跑）**：
    1. 真实模型池上不存在基线饱和（最强样本覆盖/预秩基线检测 AUROC $\le 92\%$ 且选型 Spearman $\rho \le 0.90$）；
    2. 在受控 $\alpha=0.05$ FPR 护栏下，`SCCA` 相对 `MIRA`、`TARP-CvM`、`Predictive-PCA (2601.22895)` 取得 **$\ge +8.0\text{ pp}$ 检出功效净胜**（且在模型选型轴上相对 `MIRA/TARP` 取得 **$\ge +0.10$ Spearman $\rho$ 提升**，或在低样本 $L \le 500$ / 高维 $D \ge 100$ 时间序列上显著超越 `L-C2ST` 与 `NN-CK2ST`）；
    3. 实证捕获真实训练模型中的相关性盲区或 $X$-条件失准实例（例如 `PatchTST-Prob / DeepAR-Diag` 在 `ETTh1/Weather` 上通过 `MIRA/TARP/Coord-PIT` 却被 `SCCA-Spec` 精准抓出）。
  - **STOP（立即止损回传总管）**：若 ① `TARP-CvM` 或 `Predictive-PCA` 或 `L-C2ST` 已在真实模型上全面达 $\ge 92\%$ AUROC / $\rho \ge 0.90$ 且 `SCCA` 净胜 $< +8.0\text{ pp}$；或 ② 在 `sbibm` 和 `ETT/Weather` 真实神经网络模型中找不到显著的 `MIRA/TARP` 排名反转或相关性漏检实例。

### 六、合理探索分支与终极否决线

- **若第一版机制局部偏弱，保留的 1–2 条探索备选（须经总管拍板）**：
  1. **样本自适应 Ledoit-Wolf 收缩协方差（高维 $D > |\mathcal{D}_{\text{fit}}|$ 稳健化）**：当时间序列 $D = C \times H > 200$ 接近折内样本数 $|\mathcal{D}_{\text{fit}}|$ 时，将固定 $\lambda=10^{-2}$ 替换为无参数闭式 Oracle Approximating Shrinkage（OAS / Ledoit-Wolf）或按通道-滞后 Kronecker 结构估计残差协方差，避免 $D/L \to 1$ 时样本特征向量噪声（Marchenko-Pastur 漂移）；
  2. **跨折自适应特征加权 e-value 融合**：若 Bonferroni $2\min(p^{(0)}, p^{(1)})$ 在中小样本上略保守，改用精确折内截断似然比 / 赌博 e-value（`e_avg = 0.5*(e0 + e1)`），零独立性假设下保持严格 $\mathbb{E}_{H_0}[\bar e] \le 1$ 同时提升功效。
- **终极否决线**：若 Stage-0a 零效应或反例失败，或 Stage-0b 证实真实 `sbibm` 与 `ETT/Weather` 模型上 `MIRA/TARP/Predictive-PCA/L-C2ST` 已无明显漏检与选型反转，则判定 `SCCA` 真实价值不足，果断止损并启动第 3 波候选。

### 七、双路撞车查重汇总与差异边界（详见 `novelty_audit_log.json`）

- **查重评级**：**`YELLOW`（零 `RED` 撞车）**，由 2 路无共享上下文 `research` 子代理合计 19 条查询覆盖 `Q1–Q5` + 5.7 万篇 `P-Accept`（ICML/ICLR）预取，全部 24 篇引文 arXiv ID 经 `--verify-ids` G36 核验落盘（全部 `arXiv:2612.*` 依同期豁免条款排除）。
- **核心中度近邻切割边界（均已设 `cited: true` 并纳入必测基线）**：
  - `Laajil et al.`（`2601.22895`, AISTATS'26 Workshop）：提出预测协方差 $\Sigma_q$ 的 PCA 预秩训练正则；我们在理论与实证上证明 $\Sigma_q = I_D$ 时预测 PCA 简并失明，而 `SCCA` 采用双折交叉拟合**标准化残差协方差（顶+底特征向量 + 均值偏置 + 4 阶峭度）**并具精确有限样本 Uniform 零分布与 Legendre-HSIC；
  - `Remy et al.`（`2611.15829`, 2026-11）：提出 `TARP-CvM` 训练期球覆盖损失；未证明 `MIRA` 二次矩塌缩与各向同性偏置-方差抵消流形，未解决高维欧氏球相关性盲区；
  - `Allen et al.`（`2307.05846`, QJRMS'24）：倡导手工多预秩函数+e-value；无数据驱动跨折残差谱/峭度对比与 $X$-条件 Legendre-HSIC；
  - `L-C2ST`（`2306.03580`）/ `NN-CK2ST`（`2407.16550`）/ `LADaR`（`2205.14568`）/ `R_HSIC`（`2106.00394`）/ `ERT`（`vaApZm6MKM`）：均作必测基线并在方法定位中诚实致谢 Neyman (1937) / Bröcker (2021) 的 Legendre-PIT 基与 Feldman et al. (`R_HSIC`) 的 HSIC 先驱用法。
