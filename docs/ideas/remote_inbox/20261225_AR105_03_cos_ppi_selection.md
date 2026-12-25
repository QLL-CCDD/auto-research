# 远程 Idea 调研与立项合同：`20261225_AR105_03_cos_ppi_selection`

- **提交时间**：`2026-12-25 10:18 UTC`
- **战线与编号**：`AR105`（`bench_eval_diag`） · **`AR105-03`**
- **目标会议**：**严格锁定 `ICML 2027` Main Track（非 Position Track！）**
- **ICML 2026 真录用锚定（`search-peers --venue ICML --top 10`）**：**`top-10 mean_sim = 0.214`**（`track=main`，`position_anchors = 0/10`，`pos+bench = 0/10`，零 G40/G42 告警；近邻精准命中 ICML 2026 `No Free Lunch: Non-Asymptotic Analysis of PPI (zM5MbWc6wc)`、`MEC (kWxN36TDN8)`、`General Synthetic-Powered Inference (sxLncu2Fhx)`、`Relative Instability of Model Comparison with CV (kpdyQ1GDRt)` 等）
- **参考核心锚点论文**（全部 24 篇 arXiv ID 经 G36 官方 API 全核验，严格排除 `arXiv:2612.*` 同期工作）：
  1. `PPI++: Efficient Prediction-Powered Inference`（`arXiv:2311.01453`, ICML'24 / AOAS'26, 官方仓 `aangelopoulos/ppi_py`）& `AutoEval Done Right`（`arXiv:2403.07008`, ICML 2024）
  2. `No Free Lunch: Non-Asymptotic Analysis of Prediction-Powered Inference`（`arXiv:2505.20178`, ICML 2026）
  3. `CollabEval: Statistically Efficient Collaborative Model Evaluation via Matrix Completion`（`arXiv:2607.05046`, 2026-07）& `Predictions as Surrogates (RePPI)`（`arXiv:2501.09731`, Biometrika 2025）
  4. `Multiple-Prediction-Powered Inference (MultiPPI)`（`arXiv:2603.27414`, ICLR 2026）、`Prediction-Powered Adaptive Shrinkage (PAS)`（`arXiv:2502.14166`, ICML 2025）、`Prediction-Powered Ranking`（`arXiv:2402.17826`, NeurIPS 2024）、`PP-Rank`（`arXiv:2611.13186`, 2026-11）
  5. 经典统计先驱：`Nelson & Staum (2006)`（*ACM TOMACS*，仿真排序选优中的 CRN+CV 配对失效根源）、`Evan Miller (arXiv:2411.00640)`（共享样本配对误差棒）、`Gavish & Donoho (2014)`（奇异值最优硬阈值）、`Mogstad et al. (2024)`（*REStud* 同时秩置信集）与 `Andrews, Kitagawa & McCloskey (2024)`（*QJE* 赢家条件推断，用于严格区分同时 Top-1 置信集 vs 赢家后选择推断）。
- **已核查避坑墓碑、正交性与红线边界**：
  - **与 `AR105-01`（离线 RL Critic 策略倾斜）及 `AR105-02`（样本级条件分布校准）100% 正交**，且与兄弟战线 `AR101–AR104 / AR106–AR108` 零重叠；
  - 彻底避开全部墓碑（`BENCH-01..08`, `CS-FAS`, `NV40-01`, `NV102-01..07`, `NV7-01/03`, `NV301-01`）；
  - **严格零触碰全部红线**：**零地图/导航/迷宫/SLAM**、零灵巧手/外设、零 VLA/BC/SFT/action-chunk/flow·diffusion 动作头、零 `3B+` 基模训练、零 RoboDojo/手搓 XML、零众包标注。

---

## 本波头号候选 `AR105-03`：`COS-PPI` — 当预测驱动推断伤害模型比较：配对相消崩塌与正交子空间选型

- **题型与方向**：`低工作量统计诊断 + 理论可证的多模型半监督选型与同时推断协议`（`diagnostic_and_method`） | `Bench & Eval × Prediction-Powered Inference / Model Selection`
- **核心科学问题（1 句大白话）**：为什么在共享测试集上用 `PPI++`（官方 `ppi_py` 逐模型对角模式或向量共享标量模式）比较并选出 $M$ 个候选模型中的最优者，即使在 `PPI++` 承诺“免费午餐”的渐近极限 $n\to\infty$ 下，也会破坏经典配对样本难度相消，造成**比完全不用无标注数据还差 8–12 倍的方差爆炸（永久负有效样本量）**与 **4.5 倍赢家诅咒偏差**；而全维 `RePPI` 在 $M \sim n$ 时又发生高维退化？如何构造同时实现**严格传递性、非负配对方差缩减、跨模型族群借力、以及高 $M$ 小 $n$ 稳健同时选型置信集**的统一协议？

### 一、G42 具名推翻/修正靶子（≥2 篇已发表论文，含 `ppi_py` 源码实核）与反常识预验尸

1. **靶子 1 — `PPI++`（Angelopoulos, Duchi & Zrnic, `arXiv:2311.01453`, 官方 `aangelopoulos/ppi_py/ppi_py/ppi.py`）与 `AutoEval Done Right`（Boyeau et al., ICML 2024, `arXiv:2403.07008`）**：
   - 直读 `ppi_py` 官方源码 `ppi_mean_pointestimate` 确认其仅提供两种模式：① 逐模型调用计算对角最优 $\lambda_m^*$（`coord=m`）；② 向量整体调用设 `inv_hessian = np.eye(d)` 计算单一共享标量 $\lambda$（`coord=None`）。
   - 本文给出精确闭式条件证明：**上述两种官方模式在共享测试集多模型比较中均会灾难性崩盘**——0-GPU 实测（`M=10, n=100, N=2000`）：`Diagonal PPI++` 成对 MSE 暴增至纯标注配对的 **`7.93×`**（Top-1 准确率从 `95.3%` 暴跌至 `73.0%`），`Shared-Scalar Vector PPI++` 甚至更惨达 **`12.32×`**（Top-1 跌至 `78.0%`）；全模型等性能零假设下 `Diagonal PPI++` 成对 MSE 达 **`12.14×`**，且把代理最差的模型以 **`37.7%`** 概率误选为 #1（公平值为 `8.3%`，**4.5× 赢家诅咒偏差**）！
2. **靶子 2 — `No Free Lunch: Non-Asymptotic Analysis of PPI`（Mani, Xu, Lipton & Oberst, ICML 2026, `arXiv:2505.20178`）**：
   - 将 `PPI++` 的负有效样本量刻画为单模型有限样本估计噪声（$|\rho|<1/\sqrt{n-2}$ 时出现，随 $n\to\infty$ 消失）。
   - 本文证明在共享测试集多模型比较中，只要模型间代理相关性存在非对称性（$\lambda_a^* \neq \lambda_b^*$，如 CNN 代理评 CNN vs ViT），**即使 $n\to\infty$ 且所有模型代理相关性均严格为正，成对有效样本量仍永久为负（$\text{ESS}_{\text{pair}} < 0$）**！
3. **靶子 3 — 全维 `RePPI`（Ji, Lei & Zrnic, `arXiv:2501.09731`）与成对差分 / Hodge 投影 `PPI++`（`Nelson & Staum 2006`; `Chatzi et al. 2402.17826`）**：
   - 全维 `Cross-RePPI` 在高 $M$ 小 $n$（$M=30\text{–}50, n=50\text{–}60$）下崩至 **`45.55×`**；即便加上最毒 3 行升级（`GCV-Ridge RePPI`、`Centered GCV-Ridge RePPI`、乃至利用精确无标注协方差的 `Unlabeled-Cov Matrix RePPI`），仍因 $n/2$ 标注折上估计 $M$ 维互协方差而注入 $O(M/n)$ 噪声；
   - 成对差分 `PPI++` 既破坏传递性（$\hat\Delta_{ab}+\hat\Delta_{bc}\neq\hat\Delta_{ac}$），即便做 3 行最小二乘 Hodge 传递投影（`Hodge-PairPPI++`）也无法借用同族群其他模型的干净代理难度因子，在 $M=50, n=60$ 含噪场景下 Top-1 仅 `67.3%`（MSE `0.49×`），被 `COS-PPI` 以 **`95.3%`（+28.0 pp）与 `0.08×`（6.4× 更低 MSE）**碾压！
- **反常识预验尸（`premortem_triviality`）**：本课题既非仿真文献 `Nelson & Staum (2006)`（诚实致谢其 CRN+CV 根源）的简单重述，也非 `Mani et al. (2026)` 有限样本单模型分析或 `CollabEval (2607.05046)` 稀疏金标矩阵补全的变体——① 逐行核查 `ppi_py` 源码，证出两种官方模式在 $n\to\infty$ 下均发生永久配对相消崩塌与 4.5× 零假设赢家诅咒；② 提出**精确正交均值-对比分解 + 居中无标注代理矩阵 $P F_{\text{un}}$ 上的无监督 Gavish-Donoho SVD 子空间提取**，零标注自由度吸收多架构族群难度并过滤噪声代理列，在 0-GPU 实测中全面碾压 4 条最毒 `Veto-1` 杀手基线（`Hodge-PairPPI++`、`GCV-Ridge RePPI`、`Centered GCV-Ridge RePPI`、`Unlabeled-Cov Matrix RePPI`）达 **`2.0×–6.4×` 更低 MSE 与 `+8.5` 至 `+28.0 pp` Top-1 准确率**。

### 二、四大理论/实证基石（均已完成 `g2` 0-GPU 实证检验）

1. **定理 1（渐近配对相消崩塌充要条件）**：对共享样本上任意模型对 $(a,b)$，令 $r = n/N$。逐模型边际最优 `PPI++`（$\lambda_a^*, \lambda_b^*$）在 $n\to\infty$ 极限下出现**严格负成对有效样本量（$\text{Var}_{\text{asym}}(\hat\mu_a^{\text{PPI++}}-\hat\mu_b^{\text{PPI++}}) > \text{Var}_{\text{asym}}(\bar\ell_a - \bar\ell_b)$）**的充要条件为：
   $$(1+r)\,\mathrm{Var}(\lambda_a^* F_a - \lambda_b^* F_b) > 2\,\mathrm{Cov}(\ell_a - \ell_b,\;\lambda_a^* F_a - \lambda_b^* F_b).$$
   在共享难度模型 $\ell_m = Z + \mu_m + \epsilon_m$ 下，一旦代理对齐差 $|\lambda_a^* - \lambda_b^*|$ 超出模型区分信号 $\sigma_\epsilon/\sigma_Z$，成对方差即按 $O((\lambda_a^*-\lambda_b^*)^2 \sigma_Z^2/\sigma_\epsilon^2)$ 无界膨胀！
2. **定理 2（非对称零假设赢家诅咒）**：当全池模型真实性能相同（$\mu_1=\dots=\mu_M$）但代理精度异质时，边际 `PPI++` 的异方差（代理差者方差大 $10\times$）使代理最差/最 OOD 的模型在 $\arg\min_m \hat\mu_m$ 极值抽签中被系统性过度选为 #1（0-GPU 实测 `M=12`：`37.7%` vs 公平 `8.3%`，达 **4.5×**）。
3. **定理 3（高 $M$ 小 $n$ 相变与无监督子空间最优性）**：在 $M \sim n$ 且存在多族群难度因子 $Z_1, \dots, Z_r$ 与噪声代理列时，全维 `RePPI` 即使已知精确 $\Sigma_{\tilde F\tilde F,\text{un}}$，在标注折估计 $M$ 维互协方差 $\hat\Sigma_{\tilde F\tilde L,\text{lab}}$ 仍注入 $O(M/n)$ 噪声；而将 $P F_{\text{un}}$（$N \gg n, M$）经无监督 Gavish-Donoho 硬阈值 $2.858\,\mathrm{median}(\sigma)$ 压缩至 $r \ll n$ 维对比子空间，将每模型估计自由度从 $M$ 降至 $r+1$，且零标注泄漏。
4. **`g2` 0-GPU 实测汇总（全部实测自 `cos_ppi_0gpu_stress.txt` & `cos_ppi_veto1_ridge.txt` & `cos_ppi_killer_vetos.txt`）**：
   - **单难度非对称（`M=10, n=100`）**：`Labeled=1.00× (95.3%)` \| `Diag-PPI++=7.93× (73.0%)` \| `Shared-PPI++=12.32× (78.0%)` \| **`COS-PPI=0.81× (97.7%)`**；
   - **双族群跨架构高 $M$ 小 $n$（`M=40, n=50`）**：`Labeled=1.00× (66.0%)` \| `Diag-PPI++=0.54× (64.0%)` \| `Hodge-PairPPI++=0.28× (78.0%)` \| `UnlabCov-R(1.0)=0.16× (80.0%)` \| `GCV-Ridge RePPI=0.10× (87.0%)` \| **`COS-PPI=0.07× (94.7%–98.0%, 95%-CI Cov=94.5%)`**；
   - **高 $M$ 含 15 个噪声代理（`M=50, n=60`）**：`Labeled=1.00× (57.3%)` \| `Diag-PPI++=0.51× (68.0%)` \| `Hodge-PairPPI++=0.49× (67.3%)` \| `UnlabCov-R(1.0)=0.33× (80.0%)` \| `GCV-Ridge RePPI=0.17× (82.5%)` \| `Centered-GCV-Ridge=0.14× (86.0%)` \| **`COS-PPI=0.08× (95.3%, 比 Hodge 强 +28.0 pp / 6.4×, 比 GCV-Ridge 强 +12.8 pp / 2.5×!)`**；
   - **G27 零假设（`M=12, n=100, μ=0`）**：`Diag-PPI++=12.14× (Top1偏置 37.7%)` \| `COS-PPI(r=0)=7.17× (33.0%)` \| **`COS-PPI(Subspace)=0.90× (Pair01 95%-CI Cov=95.0% 精确!)`**。

### 三、核心机制（`COS-PPI`，全局锁单一身份，严守 G29 & G30）

给定 $n$ 条共享标注样本损益矩阵 $L_{\text{lab}} \in \mathbb{R}^{n \times M}$、对应代理矩阵 $F_{\text{lab}} \in \mathbb{R}^{n \times M}$、以及 $N \gg n$ 条无标注代理矩阵 $F_{\text{un}} \in \mathbb{R}^{N \times M}$：
1. **步骤 1 — 精确正交均值-对比分解（零估计误差消除全局难度）**：
   令正交投影矩阵 $P = I_M - \frac{1}{M}\mathbf{1}\mathbf{1}^\top$，将每条样本拆为全局均值 $\bar\ell_i = \frac{1}{M}\mathbf{1}^\top \ell_i$ 与零和对比向量 $\tilde\ell_i = P\ell_i$（代理同理得 $\bar F_i, \tilde F_i$）。对全局水平 $\bar\mu$ 单独用 1D `PPI++` 估计 $\hat{\bar\mu}$（对所有成对差 $\hat\mu_a - \hat\mu_b$ 贡献严格为 0，仅降低绝对风险 MSE）。
2. **步骤 2 — 无标注对比矩阵的 Gavish-Donoho 无监督子空间提取（零标注泄漏，G29）**：
   仅在无标注居中对比矩阵 $\tilde F_{\text{un},c} = P F_{\text{un}} - \overline{P F_{\text{un}}}$ 上做 SVD，依 Gavish-Donoho 硬阈值 $r_{\text{GD}} = \#\{\sigma_k > 2.858\,\mathrm{median}(\sigma)\}$ 并锁定护栏 $r = \mathrm{clip}(r_{\text{GD}}, 1, \min(5, \lfloor n/10 \rfloor, M-1))$（显式声明固定常数，严守 G30），取右奇异基 $B_r \in \mathbb{R}^{M \times r}$ 得零均值共享对比因子 $Z_i = (\tilde F_i - \overline{P F_{\text{un}}}) B_r \in \mathbb{R}^r$。
3. **步骤 3 — $K=5$ 折交叉拟合低维岭修正与传递向量输出**：
   将 $n$ 条标注样本随机互斥切分为 $K=5$ 折（避免 $K=2$ 折拟合样本减半损失），在拟合折上对每个模型 $m$ 用特征 $X_{i,m} = [Z_i,\; \tilde F_{i,m}] \in \mathbb{R}^{r+1}$ 做尺度不变岭回归（锁定 $\gamma=10^{-2}$，按 $(1+n/N)^{-1}$ 缩放）拟合 $\hat\beta_m^{(k)}$，在互斥评估折计算修正对比均值 $\hat\delta_m^{\text{COS}}$，合成严格传递分数向量 $\hat\mu^{\text{COS}} = \hat{\bar\mu}\mathbf{1}_M + \hat\delta^{\text{COS}}$。
4. **步骤 4 — 精确双项联合协方差与同时 Top-1 / 秩置信集（严格区分同时推断 vs 条件赢家推断）**：
   计算交叉拟合标注校正残差 $\text{rect}_{i,m}$ 与无标注折均校正项 $\bar u_{j,m}$，构建完整 $M\times M$ 联合协方差：
   $$\hat\Sigma_{\text{COS}} = \frac{1}{n}\widehat{\mathrm{Cov}}(\text{rect}_{\text{lab}}) + \frac{1}{N}\widehat{\mathrm{Cov}}(\bar u_{\text{unlab}}).$$
   基于 $\hat\Sigma_{\text{COS}}$ 执行学生化 max-$t$ 乘子自助法（$B=2000$），输出全部 $\binom{M}{2}$ 成对差的同时 $(1-\alpha)$ 置信带与 `Mogstad et al. (2024)` 风格同时 Top-1 胜者集 $\hat{\mathcal{S}}^*_{1-\alpha}$（显式说明其与 `Andrews et al. (2024)` 条件后选择推断的边界区别）。

### 四、拟规划正文 5 个核心图表槽位（严格对齐 ICML 2027 Main Track）

1. **Fig. 1（机理相图与反常识定调双联图）**：左图为解析相图——横轴代理非对称度 $|\lambda_A^*-\lambda_B^*|$、纵轴共享难度信噪比 $\sigma_Z/\sigma_\epsilon$，清晰标出 `Diagonal PPI++` 与 `Shared-Scalar PPI++` 落入永久负成对有效样本量（$\text{ESS}_{\text{pair}} < 0$）的红区边界；右图为 $M/n$ 标度曲线（$M \in [10, 60], n=60$），展示 `Full-M RePPI`、`UnlabCov-RePPI`、`GCV-Ridge RePPI`、`Hodge-PairPPI++` 与 `COS-PPI` 的成对 MSE 与 Top-1 准确率分叉。
2. **Table 1（主对比套件 1：视觉多架构选型 `CIFAR-100` & `ImageNet-V2`，32 个真实 `<90M` 预训练模型）**：在 0-1 错误率与 Brier/CE 损失下（$n \in \{50, 100, 200\}, N=5\text{k}\text{–}10\text{k}$，有机单族 CNN 代理自然形成 CNN vs ViT 代理对齐非对称），同表对比 `COS-PPI` 与全部 10 条基线的**成对 MSE 比值**、**Top-1 选型准确率 / NFoO 遗憾**、**同时 95% Top-1 胜者集覆盖率与集合大小**。
3. **Table 2 / Fig. 2（主对比套件 2：表格地理漂移选型 `Folktables ACSIncome` & `ACSPublicCoverage`，32 个真实多族 ML 模型）**：CA 源域训练 4 大类模型（XGBoost/LightGBM/MLP-Tabular/RF-Logistic）+ 廉价源域代理，在 TX/NY 真实分布漂移目标域上评测 $n \in \{50, 100, 200\}$ 的选型精度、有效样本量倍数（ESS Multiplier）与跨家族比较偏差。
4. **Fig. 3（内部机理直接解剖：有机多族难度奇异谱与异质代理赢家诅咒）**：在真实 `ImageNet-V2` 与 `Folktables` 代理矩阵 $P F_{\text{un}}$ 上直接绘制奇异值谱与 Gavish-Donoho 截断线（可视化第 1–3 主奇异向量如何精准分离 CNN vs ViT 与树模型 vs 神经网的家族难度子空间），并直接度量真实模型池上 `Diagonal PPI++` 的逐模型 $\hat\lambda_m^*$ 异方差与误选倾向。
5. **Table 3（精简刀口消融 + G27/G37 严格校准审计表）**：在代表基准（`ImageNet-V2` + `ACSIncome`）上消融 4 个关键部件（① 去掉正交均值-对比分解；② 去掉 Gavish-Donoho 无监督 SVD，即 $r=0$ 仅自身居中代理；③ 固定秩 $r \in \{1, 2, 3, 5\}$ vs 自动 GD 阈值；④ 岭系数 $\gamma \in \{10^{-3}, 10^{-2}, 10^{-1}\}$ 与折数 $K \in \{2, 5\}$），并同表报告 G27 零假设 FWER 与 G37 孪生校准通过率。

---

### 五、精确可执行的 Stage-0a & Stage-0b 实验合同（供总管派发独立实验对话）

> **全局硬约束（G1–G37 / G42–G43）**：
> - **精度与硬件（G12）**：严格 `torch.float32`（显式设 `allow_tf32 = False`）；全对比臂跑在同一张物理 GPU 上（Colab L4/T4 仅需推理 `<90M` `timm` 模型 + 训练轻量表格模型，总计 `< 2.0 GPUh`）；原子写无 BOM UTF-8 JSON；严禁删生成 JSON 的 `.py` 脚本（G35）。
> - **防泄漏与样本独立（G5/G6/G29）**：`probe_seeds = [0, 1]` 与 `holdout_seeds = [101, 202, 303]` 严格互斥；每次蒙特卡洛切分严格无放回划分 $n$ 标注集与 $N$ 无标注集；无监督 Gavish-Donoho SVD **仅在无标注矩阵 $F_{\text{un}}$ 上计算，严禁触碰标注集 $L_{\text{lab}}$**；`Folktables` 严格按州隔离源域/目标域。
> - **反稻草人直核（G8）**：`Diagonal PPI++` 与 `Shared-Scalar Vector PPI++` 严格按 `aangelopoulos/ppi_py` 官方公式实现，严禁魔改削弱基线。

#### Stage-0a：G27 零假设校准 + 渐近崩塌相图 + 四大杀手基线 + G37 孪生校准（~0.2 GPUh）

1. **实验 A1 — G27 零假设校准与同时胜者集 FWER（`μ = 0`，500 次 MC）**：覆盖 $M \in \{10, 30, 50\} \times n \in \{60, 100, 200\} \times$（连续高斯 + 二值 0-1 伯努利损失），核验 `COS-PPI` 成对 95%-CI 覆盖率落于 `[92%, 98%]`、同时 max-$t$ 胜者集 FWER $\le 5\%$（95% 上界 $\le 8\%$），并同表复现 `Diagonal PPI++` 的 4.5× 零假设赢家诅咒。
2. **实验 A2 — 渐近崩塌与高 $M$ 小 $n$ 相变对决**：覆盖单难度非对称、双族群跨架构（$M=40, n=50$）、含 15 噪代理（$M=50, n=60$）以及**全同质高质量代理护栏测试**（验证在无非对称退化时 `COS-PPI` 不劣于 `Diagonal PPI++`），同场对决全部 10 条基线（含 `Hodge-PairPPI++`、`GCV-Ridge RePPI`、`Centered GCV-Ridge RePPI`、`Unlabeled-Cov Matrix RePPI`、`CollabEval`-adapted SVD、`PAS`）。
3. **实验 A3 — G37 有限样本孪生正对照**：同分布随机切半孪生检验，`g37_release_ok = true`。
- **Stage-0a 硬通过 / 止损门槛**：
  - **PASS**：A1 覆盖率 `[92%, 98%]` 且 FWER 上界 $\le 8\%$；A2 中 `COS-PPI` 相对两种官方 `ppi_py` 模式降 MSE $\ge 3\times$，相对 `Hodge-PairPPI++` 与 `GCV-Ridge RePPI` 降 MSE $\ge 1.5\times$ 且 Top-1 领先 $\ge +6\text{ pp}$，且同质代理护栏下 MSE $\le 1.05\times$ 最优基线；A3 通过 G37。
  - **STOP**：任一条未达标 $\implies$ 0.3 GPUh 内立即止损！

#### Stage-0b：真实公开视觉与表格多架构选型实测（~1.5–2.0 GPUh，零合成噪声！）

1. **套件 1 — 视觉多架构选型（`CIFAR-100` & `ImageNet-V2`，`timm` / `torchvision` 真实预训练模型，全 `<90M` 参数）**：
   - 加载 $M=32$ 个真实跨家族视觉模型（8 个 ResNet/ResNeXt + 8 个 ConvNeXt + 8 个 ViT + 8 个 Swin/DenseNet/EfficientNet，在 `CIFAR-100` 上用公开预训练或标准 20-epoch 线性/微调头部、在 `ImageNet-V2` 上直接零训练前向推理全部 10,000 张真图，严格 FP32！）；
   - 有机廉价代理：用单一冻结轻量 CNN（如 `ResNet-34`/`ResNet-50` 软标签分布）计算每个候选模型在每张图上的期望 0-1 错误率与 Brier 损失构成 $F \in \mathbb{R}^{10000 \times 32}$；
   - 评测 200 次无放回子采样（$n \in \{50, 100, 200\}$ 金标，$N = 5000$ 无标注），报告所有 10 条基线的成对 MSE 比、Top-1 选型准确率、Top-1 NFoO 遗憾、同时 95% 胜者集覆盖率与集合大小。
2. **套件 2 — 表格地理漂移选型（`Folktables` `ACSIncome` & `ACSPublicCoverage`）**：
   - 在源州（CA）训练 $M=32$ 个真实跨家族表格模型（8 个 XGBoost + 8 个 LightGBM + 8 个 MLP/ResNet-Tabular + 8 个 RandomForest/Logistic-Spline）及 1 个源域轻量代理（浅层 GBDT 或小型 MLP）；
   - 在真实漂移目标州（TX / NY，$N=10,000$）上跑 200 次无放回子采样（$n \in \{50, 100, 200\}$），评测 0-1 错误率与 Brier 损失下的全部指标与 10 条基线。
- **Stage-0b 硬通过 / 止损门槛**：
  - **PASS（进 Tier-1 全套件 5-seed + 多种代理类型扩跑）**：
    1. 真实数据上基线未饱和（在 $n=50\text{–}100$ 下最强基线 Top-1 选型准确率 $\le 94\%$）；
    2. 真实模型池上**有机复现** `Diagonal PPI++` 或 `Shared-Scalar PPI++` 的跨架构配对相消退化（对跨家族模型对如 CNN vs ViT 或 GBDT vs MLP 出现 MSE 劣于纯标注配对或显著低于 `COS-PPI`）；
    3. `COS-PPI` 在两套件上相对最强竞争基线（`Labeled-Only Paired`, `Diagonal PPI++`, `Hodge-PairPPI++`, `GCV-Ridge RePPI`, `PAS`）取得 **$\ge +4.0\text{ pp}$ Top-1 准确率净胜** 或 **$\ge 1.25\times$ 成对 MSE 缩减（且同时 95% 胜者集大小缩小 $\ge 15\%$ 并保持覆盖 $\ge 93\%$）**。
  - **STOP（立即止损回传总管）**：若真实 `CIFAR-100/ImageNet-V2` 与 `Folktables` 池上跨架构代理对齐高度对称导致 `Diagonal PPI++` 与 `Labeled-Only Paired` / `GCV-Ridge RePPI` 均已打平 `COS-PPI`（Top-1 净胜 $< +4.0\text{ pp}$ 且 MSE 缩减 $< 1.25\times$），则诚实止损，不烧 Tier-1 卡时！

### 六、合理探索分支与终极否决线

- **若第一版机制在二值 0-1 损失或小 $n$ 上局部偏弱，保留的 1–2 条探索备选（须经总管拍板）**：
  1. **加权正交中心化（Precision-Weighted Contrast Centering）**：当池内混入大量劣质/随机检查点时，普通等权行均值 $\bar\ell_i$ 可能被离群弱模型污染；可按无标注代理均值排序仅用前 50% 强模型（或无标注方差倒数加权）定义参考锚点 $\bar\ell_{i,w} = \sum_m w_m \ell_{i,m}$（严格仅依赖 $F_{\text{un}}$，保持零标注泄漏与严格传递性！）；
  2. **非对称 0-1 损失的逻辑斯蒂/非负裁剪校正**：对二值 0-1 损失对比 $\tilde\ell_{i,m} \in [-1, 1]$，在交叉拟合步骤中对预测对比做有界非线性重校准（仍保持交叉拟合严格无偏！）。
- **终极否决线**：若 Stage-0b 在 `ImageNet-V2 / CIFAR-100` 与 `Folktables` 真实模型池上证实跨架构代理相关性并不呈现显著非对称性，或 `Hodge-PairPPI++` / `GCV-Ridge RePPI` 已直接追平 `COS-PPI`，则彻底止损该题。

### 七、双路撞车查重汇总与差异边界（详见 `novelty_audit_log.json`）

- **查重评级**：**`YELLOW`（零 `RED` 撞车）**，由 2 路无共享上下文 `research` 审计员合计 16 条查询覆盖 `Q1–Q5` + 5.7 万篇 `P-Accept`（ICML/ICLR）预取，全部 24 篇引文 arXiv ID 经 `--verify-ids` G36 核验落盘（全部 `arXiv:2612.*` 依同期豁免条款排除）。
- **核心近邻切割边界（均设 `cited: true` 并纳入必测基线）**：
  - `CollabEval`（`2607.05046`, 2026-07）：面向稀疏金标历史锚点矩阵补全，未证明 `PPI++` 渐近配对相消崩塌，无正交均值-对比分解、无无标注代理矩阵 Gavish-Donoho SVD、无同时 Top-1 置信集；
  - `RePPI`（`2501.09731`）：全维交叉拟合重校准，在 $M \sim n$ 时受 $O(M/n)$ 互协方差噪声拖累（实测连 `GCV-Ridge` / `UnlabCov-Ridge` 均弱于 `COS-PPI` `2.0×–4.3×`）；
  - `Nelson & Staum (2006)`：致谢其仿真 CRN+CV 根源；本文推进至自适应 `PPI++` 渐近负 ESS 定理、零假设 4.5× 赢家诅咒与传递子空间借力；
  - `No Free Lunch`（`2505.20178`, ICML'26）/ `MultiPPI`（`2603.27414`, ICLR'26）/ `PAS`（`2502.14166`, ICML'25）/ `AutoEval`（`2403.07008`, ICML'24）/ `Chatzi`（`2402.17826`）/ `PP-Rank`（`2611.13186`）：全部明确切割并纳入基线表。
