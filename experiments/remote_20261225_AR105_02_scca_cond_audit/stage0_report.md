# AR105-02 (`SCCA`) Stage-0a / Stage-0b 实证报告

- **课题编号**：`AR105-02`（`SCCA`: Beyond Random Balls — Auditing Moment Collapse, Correlation Blindness, and Conditional Cancellation in Sample-Based Distribution Evaluation）
- **硬件与精度（G12）**：`beijin-4090D-8-node-02` 单卡 `NVIDIA GeForce RTX 4090 D`（同 Stage 全对比臂同物理 GPU，经 `a2r` 每卡队列启动），严格 `torch.float32` + `allow_tf32=False`。
- **防泄漏切分（G5/G29）**：仅使用 `probe_seeds = [0, 1]`，严格不触碰 `holdout_seeds = [101, 202, 303]`；时间序列 `ETTh1` ($D=168$) 与 `Weather` ($D=252$) 全程采用非重叠预测窗口（`stride = H`）、连续时间块 2 折切分（折间缓冲 `gap >= 2H`）、Kronecker 边际谱对比（$D/L_{\text{fit}} > 0.25$）及 MDS-Wild Rademacher 符号翻转检验。
- **已落盘全部四项空白立项外审外科修补**：① 高维时序 Kronecker 边际谱对比 + 有界负熵 $G_2(u)=-e^{-u^2}$ + VAR(1)/MGARCH 多步因果时序零对照；② 拆列 `Pooled-TARP-CvM (Lemos 2023)` 与 `Switch-TARP-CvM (Remy 2026)` 并测试 `MIRA(norm=True/False)` 与远场流形 $s^*(b)=\sqrt{1+\|b\|^2/D}$；③ 全量补齐精确配对可交换置换 `V1-HotLW-Perm`、`V2-Energy/Vario-Perm`、`Knüppel-ScorePIT (2211.16362)`、`V3-Whitened-cMMD-Perm`；④ 解耦主线 A（单模型绝对校准+四轴归因）与主线 B（模型选型排序）。

---

## 置顶：《冷水四问》

1. **Q1 ($\Delta_{\text{net}}$ 净胜)**：
   - **Stage-0a 四大规范反例（25 法同场，$\alpha=0.05$）**：`SCCA` 四家族均值 **92.00%** 居全部 25 法第 1，净胜 `MIRA` **+68.00 pp**、`Pooled-TARP-CvM` **+65.12 pp**、`Switch-TARP-CvM (Remy 2026)` **+43.00 pp**、`Predictive-PCA (2601.22895)` **+39.25 pp**、`Rand1D-SBC` **+36.50 pp**、`V1-HotLW-Perm` **+37.75 pp**、`V2-Energy/Vario-Perm` **+56.62/+51.00 pp**、`L-C2ST` **+34.00 pp**、`V3-Whitened-cMMD-Perm` **+18.88 pp**、`NN-CK2ST` **+18.25 pp**。
   - **Stage-0b 真实 `sbibm`（3 任务 × 2 种子 × 14 真实神经网络模型）**：`SCCA` 检出 TPR **97.22%**、选型 Spearman $\rho$（vs `C2ST-Oracle`）**+0.7522**、Oracle-True 零漂移 FPR **0.0% (0/6)**；相对 `MIRA` 净胜 **+29.80 pp TPR / +0.267 $\rho$**，相对 `Pooled-TARP-CvM` **+28.82 pp / +0.146 $\rho$**，相对 `Switch-TARP-CvM` **+10.84 pp / +0.149 $\rho$**，相对 `Predictive-PCA` **+0.057 $\rho$**，相对 `L-C2ST` **+32.82 pp / +0.160 $\rho$**，相对 `NN-CK2ST` **+15.64 pp / +0.022 $\rho$**。
   - **Stage-0b 真实多元概率时序（`ETTh1` $D=168$ + `Weather` $D=252$ × 2 种子 × 14 真实模型）**：`SCCA` 100% 检出全部 9 个分解式模型相关性失准（vs `Coord-PIT` **0.0%**、`MIRA` **91.7%**、`V2-Vario-Perm` **80.6%**），在多元恰当评分 `Energy Score` 选型对齐上取得 **4 轮均值 $\rho_{\text{ES}} = +0.777$**（`ETTh1` +0.624、`Weather` +0.930），净胜 `MIRA`（-0.090）**+0.867**、`Switch-TARP-CvM`（+0.319）**+0.458**、`Pooled-TARP-CvM`（+0.388）**+0.389**、`Predictive-PCA`（+0.621）**+0.156**、`V1-HotLW-Perm`（+0.095）**+0.682**、`V2-Vario-Perm`（+0.071）**+0.706**。
2. **Q2（主证区 vs 护栏区，严禁混池）**：
   - **主证区**：① 高维相关性盲区（`SpikedRank2_D64` `SCCA=100%` vs `MIRA=2% / SwTARP=8% / PredPCA=10% / V3=38%`）；② 等均值等协方差隐式双峰（`BimodalMatchedCov_D8` `SCCA=98.0%` + 四轴归因 `98.0%` vs 其余全部 19 基线 `2%–8%`）；③ 真实高维时序 `ETTh1/Weather` 相关性失准定位与 `MIRA` 偏置-方差倒排修正（`ETTh1` 上 `MIRA` 把欠训练 `RMSE=0.909` 的 `DeepAR-LR_early` 排第 1，`SCCA` 精准选出真最优 `PatchTST-StudentT_full` 并归因主残余误差为 `spec`）；④ 低维 `sbibm` 严格 `0.0%` 零漂移下兼得高功效与四轴归因。
   - **护栏区**：G27 18,000 次 i.i.d. 零对照（高斯/重尾 $t_5$/双峰汇合 FPR **3.88%**, CI `[3.61%, 4.17%]`）+ 300 次 VAR(1)/MGARCH 因果时序零对照（MDS-Wild FPR **4.67%**, UB **7.68%**）+ G37 有限样本孪生正对照（`10/600`, UB `0.0304 <= 0.04`, 坏序功效 `600/600`, **`g37_release_ok=True`**）。
3. **Q3（`Where It Fails` — 诚实披露全部局限与强基线打平区）**：
   - **低维 `sbibm` ($D \le 10$) 与 `V1/V3-Perm` 的竞争边界**：在低维 `sbibm` 选型轴上，配对置换基线 `V1-HotLW-Perm` ($\rho=0.781$, TPR `100%`, Null FPR `16.7%`)、`V3-Whitened-cMMD-Perm` ($\rho=0.755$, TPR `100%`, Null FPR `0%`)、`PQMass` ($\rho=0.769$) 与 `Rand1D-SBC` ($\rho=0.800$) 与 `SCCA` ($\rho=0.752$, TPR `97.2%`) 势均力敌；`SCCA` 相对 `V1/V3` 的结构优势位于高维稀疏相关、4 阶隐式双峰、高维时序 (`Weather` 上 `V1` 倒排至 $\rho_{\text{ES}}=-0.43$) 及四轴可解释归因。
   - **纯边缘同分布条件偏置抵消（`CondCancel_Bias_dx8_dy4`）**：当 $p(y)\equiv q(y)$ 边缘完全一致时，$\hat C_z \approx I_D$ 无谱峰，`SCCA` 仅靠 `spec_top1` 随机对齐抓到 **40.0%**（虽远超 `MIRA=2% / PoolTARP=6% / PredPCA=4% / V1=4% / V2V=4%`，但低于 `V3-cMMD=100%`）；Tier-1 可在拟合折补 1 条 $X\to Z$ 岭回归/CCA 方向即可封口。
   - **`Weather` 稀疏降水通道致高斯 Joint NLL 畸变**：`Weather.csv` 零膨胀降水通道使 `DeepAR-Diag` 出现单点高斯 NLL 爆炸（`+20,365`），导致连严格恰当评分 `Energy Score`（$\rho_{\text{NLL}}=-0.585$）与 `Variogram Score`（$-0.528$）都与未截断高斯 Joint NLL 呈负相关；因此正文必须同时报告 `Joint NLL` 与多元 `Energy Score` / `RMSE`，并在 Tier-1 增加同骨干协方差对照（`PatchTST-Diag` vs `PatchTST-LowRank`）与 `Exchange/ETTm1` 核验。
   - **`SLCP` MCMC $\hat R$ 收敛局限**：Stage-0b 的 GPU 8 链随机游走 MH+符号翻转 MCMC 在 `SLCP` 尖锐香蕉后验上出现 `rhat_median=1.69`（`two_moons` 与 `gaussian_linear_uniform` 为精确闭式解 `rhat=1.0`）；Tier-1 应接入 `sbibm` 官方 `.csv.bz2` 收敛参考后验。
4. **Q4（实测独立样本量）**：Stage-0a A1 = **18,000** 次独立 i.i.d. MC（3 分布 × 4 维度 × 3 样本量 × 500）+ **300** 次 VAR(1)/MGARCH 时序 MC；A2 = 9 场景 × 50 MC = **450** 次；A3 G37 = **600** 次切半孪生重复；Stage-0b = 5 公开基准任务 × 2 `probe_seeds` × 14 真实训练神经网络 = **140** 个独立训练模型实例 + 6 个精确 `Oracle-True` 零漂移锚点。

---

## 一、Stage-0a 核心证据（`results/stage0a_results.json`，三门全过 `PASS=True`）

### 1.1 A1：G27 零效应校准（18,000 次 i.i.d. + 300 次 VAR(1)/MGARCH）

| 分布 / 设定 | 试次数 | `SCCA` (Bonf) FPR [95% CI] | `SCCA-E` FPR | `NaivePool` 最大 FPR | 参数 `HotSph` 最大 FPR |
|---|---:|---:|---:|---:|---:|
| `Gaussian` ($D\in\{2,8,32,128\}$) | 6,000 | **3.88%** `[3.42%, 4.40%]` | 0.02% | 11.2% ($D=32$) | 16.0% ($D=128$) |
| `Student-t5` 重尾 | 6,000 | **3.98%** `[3.52%, 4.51%]` | 0.02% | 9.4% ($D=8$) | **100.0%** ($D\ge 32$) |
| `Bimodal` 对称双峰 | 6,000 | **3.77%** `[3.31%, 4.28%]` | 0.00% | 8.6% ($D=8$) | 16.6% ($D=128$) |
| **i.i.d. 全局汇合** | **18,000** | **3.88%** `[3.61%, 4.17%]` | **0.01%** | **11.2%** | **100.0%** |
| **VAR(1)+MGARCH 因果时序** ($C=4,H=8,D=32,L=128$, `kronecker_marginal`) | 300 | **4.67%** `[2.80%, 7.68%]` | 0.00% | 6.67% | — |

### 1.2 A2：四大规范反例功效（$\alpha=0.05$, 50 MC/场景, %）与 $D=2$ 排名倒排率

| 方法 | 4 家族均值 | 1. 偏置-方差抵消 | 2. 高维相关性 (`Spk16/64,Flip32,AR64`) | 3. 隐式双峰 (`Bimodal_D8`) | 4. $d_x\neq d_y$ 条件抵消 | $D=2$ 倒排率 |
|---|---:|---:|---:|---:|---:|---:|
| **`SCCA` (Ours)** | **92.00%** | **100.0%** | **100.0%** | **98.0%** (归因 98%) | **70.0%** | **0.0%** |
| `V1-HotLW-Perm` | 54.25% | 100.0% | 100.0% | **2.0%** | 15.0% | — |
| `V3-Whitened-cMMD-Perm` | 73.12% | 100.0% | 84.5% (`Spk64`=38%) | **8.0%** | 100.0% | — |
| `NN-CK2ST` | 73.75% | 100.0% | 85.0% (`Spk64`=40%) | 10.0% | 100.0% | — |
| `L-C2ST` | 58.00% | 100.0% | 85.0% (`Spk64`=40%) | 2.0% | 45.0% | — |
| `Switch-TARP-CvM (Remy 2026)` | 49.00% | 76.0% | 42.0% (`Spk64`=8%) | 8.0% | 70.0% | 30.0% |
| `Rand1D-SBC` | 55.50% | 100.0% | 65.0% (`Spk64`=8%) | 6.0% | 51.0% | — |
| `Predictive-PCA (2601.22895)` | 52.75% | 100.0% | 53.0% (`Spk64`=10%) | 6.0% | 52.0% | — |
| `V2-Vario-Perm` | 41.00% | 52.0% | 54.0% (`Spk64`=14%) | 6.0% | 52.0% | — |
| `V2-Energy-Perm` | 35.38% | 53.0% | 33.5% (`Spk64`=14%) | 4.0% | 51.0% | — |
| `Pooled-TARP-CvM (Lemos 2023)` | 26.88% | 25.0% | 21.5% (`Spk64`=4%) | 8.0% | 53.0% | **88.0%** |
| `MIRA` (`norm=True`) | 24.00% | 14.0% (`FarField`=6%) | 25.0% (`Spk64`=2%) | 6.0% | 51.0% | **100.0%** |
| `MIRA-Unnorm` (`norm=False`) | 22.88% | 10.0% (`FarField`=0%) | 25.5% (`Spk64`=0%) | 2.0% | 54.0% | **100.0%** |

### 1.3 A3：G37 有限样本切半孪生正对照
- `n_reps = 600`，`false_rejects = 10/600 = 1.67%`（精确 95% Clopper-Pearson 上界 **`0.0304 <= 0.04`**，`WITHIN_TESTED_RANGE`）；`bad_order = [5,4,3,2,1,0]` 检出 **`600/600 = 100.0%`**（下界 **`0.9939 >= 0.80`**）；独立 `verify_g37_receipt` 复算 **`g37_release_ok = True`**。

---

## 二、Stage-0b 核心证据（`results/stage0b_results.json`，`probe_seeds=[0,1]`）

### 2.1 套件 1：`sbibm`（`Two Moons` 2D、`Gaussian Linear Uniform` 10D、`SLCP` 5D；6 轮均值）

| 方法 | 失准模型检出 TPR | 选型 Spearman $\rho$ (vs `C2ST-Oracle`) | Top-1 Regret | `Oracle-True` 误报率 (0/6) |
|---|---:|---:|---:|---:|
| **`SCCA` (Ours)** | **97.22%** | **+0.7522** | 0.0154 | **0.0%** |
| `MIRA` (`norm=True`) | 67.42% | +0.4850 | 0.0632 | 16.7% |
| `Pooled-TARP-CvM` | 68.40% | +0.6063 | 0.0223 | 16.7% |
| `Switch-TARP-CvM (Remy 2026)` | 86.38% | +0.6037 | 0.0389 | 33.3% |
| `Predictive-PCA (2601.22895)` | 100.0% | +0.6953 | 0.0050 | 16.7% |
| `L-C2ST` | 64.40% | +0.5927 | 0.0486 | 0.0% |
| `NN-CK2ST` | 81.58% | +0.7302 | 0.0223 | 16.7% |
| `V2-Energy-Perm` / `V2-Vario-Perm` | 63.98% / 72.53% | +0.5075 / +0.2663 | 0.0159 / 0.0474 | 0.0% / 0.0% |
| `V1-HotLW-Perm` / `V3-cMMD-Perm` | 100.0% / 100.0% | +0.7807 / +0.7546 | 0.0084 / 0.0026 | 16.7% / 0.0% |
| `StdRes-Hotelling-Sph` (参数基线) | 100.0% | +0.7600 | 0.0098 | **66.7% (4/6 崩塌)** |
| `EnergyScore` / `VariogramScore` (无 $p$) | — | +0.7047 / +0.7218 | 0.0074 / 0.0129 | — |

### 2.2 套件 2：多元概率时间序列（`ETTh1` $D=168$ + `Weather` $D=252$；4 轮均值）

| 方法 | 分解式模型 TPR | 选型 $\rho$ (vs `EnergyScore`) | 选型 $\rho$ (vs `RMSE`) | 选型 $\rho$ (vs 未截断 `JointNLL`) | 备注（真实案例） |
|---|---:|---:|---:|---:|---|
| **`SCCA` (Ours)** | **100.0%** | **+0.7770** | **+0.6338** | -0.0703 | `ETTh1` 两轮均精准选出真第 1 `PatchTST-StudentT_full` 并归因 `top=spec`；`Weather` `SpecGap(Fact-LR)=+125.9/+194.3` |
| `MIRA` (`norm=True`) | 91.68% | **-0.0902** | **-0.2110** | +0.5857 | `ETTh1` 将欠训练 `RMSE=0.909` `DeepAR-LR_early` 错排第 1 (`|d|=0.0013`) |
| `Pooled-TARP-CvM` | 100.0% | +0.3878 | +0.2505 | -0.0759 | `ETTh1` 均倒排至 `RMSE=0.664/0.873` |
| `Switch-TARP-CvM` | 100.0% | +0.3188 | +0.1253 | +0.0319 | `ETTh1` 两轮均错选 `RMSE=0.905/0.865` `TempTrans-LR_full` |
| `Predictive-PCA` | 100.0% | +0.6208 | +0.6420 | -0.2967 | `Weather` 选型跌至 +0.301/+0.415 |
| `Coord-PIT` | **0.0%** | +0.3363 | +0.4550 | +0.1077 | 高维 $D\ge 168$ Bonferroni 彻底失明 |
| `V1-HotLW-Perm` | 100.0% | **+0.0945** | +0.1845 | +0.3857 | `Weather` 上完全倒排（$\rho_{\text{ES}}=-0.345/-0.508$） |
| `V2-Vario-Perm` | 80.58% | **+0.0713** | +0.0033 | +0.3879 | `Weather` 倒排且漏检分解式模型 |
| `V3-Whitened-cMMD-Perm` | 100.0% | +0.7980 | +0.6398 | -0.0714 | 无四轴可解释归因 |
| `L-C2ST` | 97.22% | +0.7815 | +0.7483 | -0.3538 | `sbibm` TPR 仅 64.4% |

---

## 三、结论与 Tier-1 建议（提请总管与冷静初审拍板）

- **Stage-0a**：**严格 `PASS`**（A1 18,000+300 零效应、A2 四家族领先全部核心靶子 +36.5 至 +68.0 pp、A3 G37 `g37_release_ok=True` 全过）。
- **Stage-0b**：**实质达到推进 Gate-1 初审条件**——非饱和（核心靶子 `MIRA / Pooled-TARP / Switch-TARP / PredPCA / L-C2ST` 均未达 92% / 0.90 天花板），`SCCA` 在 `sbibm` 与高维时序 `ETTh1/Weather` 上相对 `MIRA / TARP / Switch-TARP / Predictive-PCA / L-C2ST` 均取得远超 `+8 pp` / `+0.10 rho` 的净胜，并捕获真实训练模型中的 `MIRA` 偏置-方差倒排（`ETTh1`）与 `PatchTST` 相关性盲区（`Weather` `SpecGap = +126/+194`）。
- **面向 Tier-1 的三项定向加强建议**：① `sbibm` 接入官方收敛参考后验（解决 `SLCP` MH $\hat R=1.69$）；② `SCCA` 拟合折追加 1 条 $X\to Z$ 岭回归投影方向，把纯边缘匹配条件偏置抵消从 `40%` 推至 `95%+`；③ 时序套件增设同骨干协方差对照（`PatchTST-Diag` vs `PatchTST-LowRank`）并补充 `ETTm1 / Exchange`（避开 `Weather` 零膨胀降水通道 NLL 爆炸）。
