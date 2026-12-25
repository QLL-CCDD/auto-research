# AR105-01 (`CFTA`) Stage-0a & Stage-0b 实验报告与诚实证伪结论

**最终判定：`STOP`（诚实证伪 / Honest Scientific Falsification，建议不再投入 Tier-2 GPU 算力，不触发初审送审或写稿）**

- **实验目录**：`experiments/remote_20261225_AR105_01_cfta_critic_tilt/`
- **合规修正**：已彻底删除全部地图/导航/迷宫任务（`antmaze-medium` / `pointmaze-medium`），锁定纯控制（D4RL v2 MuJoCo：`hopper-medium-replay`, `walker2d-medium-replay`, `hopper-medium-expert` 非劣效护栏）与纯桌面机械臂操控（OGBench：`cube-single-play-singletask-task1-v0`）；严格落地立项外审 5 项 P0 补丁（逐状态标准化 + KL 预算索引 $\mathcal{K}=\{0.05..4.0\}$ + 公共 $M=4$ 异构轨迹切分审计尺子 + 全 12 臂选择基线含 `Trajectory_Split_Ensemble_LCB`/`Same_Data_Ensemble_LCB`/`Topk_Fold_Rank_Agreement`/`FQE_OPS` + 同源 4-fold IQL Critic 底座 17 臂提取 + 闭环无偏 Oracle 与精确 1 步 MuJoCo 物理 `ADAC` 审计）。
- **算力与数值精度（G12）**：Stage-0a 运行于 Colab `Tesla T4`（严格 `torch.float32`, `allow_tf32=False`）；Stage-0b 全部 4 任务 × 2 种子（8 组）均运行于 `beijin-4090D-8-node-02` 同款 `NVIDIA GeForce RTX 4090 D`（严格 `torch.float32`, `allow_tf32=False`，每任务所有臂在单张物理 GPU 上跑完，无混合卡型）。

---

## 冷水四问（Cold-Water Four Questions）

- **Q1（净增益 $\Delta_{\text{net}}$）**：
  - **选择轴（Top-1 NFoO）**：全部 8 组均值 `CFTA = 57.74%` vs 最强离线基线 `Trajectory_Split_Ensemble_LCB = 56.83%`（**$\Delta_{\text{net}} = +0.91\text{ pp}$**，远低于立项门槛 `+5.0 pp`，且 Spearman $\rho$ 更低：`+0.388` vs `+0.426`）；在主证 3 任务（6 组）上，`CFTA = 59.28%` 低于 `Same_Data_Ensemble_LCB = 67.10%`（**$-7.82\text{ pp}$**）与 `Trajectory_Split_Ensemble_LCB = 59.44%`（**$-0.16\text{ pp}$**）。
  - **提取轴（同源 4-fold IQL 底座，归一化得分）**：全部 8 组均值 `CFTA_AWR = 24.02`，排名 17 臂中第 9，低于 `Fixed_beta_3.0 (35.54, -11.53)`、`Fixed_beta_1.0 (33.66, -9.64)`、`TD3_Noise_Smoothing_AWR (27.28, -3.26)` 及单标量 `Global_CrossFold_delta_star (24.90, -0.88)`；仅微弱高于 `Uniform_LCB_lam1.0 (23.76, +0.26)`。
- **Q2（主证区 vs 非劣效护栏区分层）**：
  - **主证区（`hopper-mr` + `walker2d-mr` + `cube-single`）**：仅 `walker2d-medium-replay` 出现选择轴强正增益（`CFTA = 100.0%` vs `TrajLCB = 76.4%`, `+23.6 pp`），但在 `hopper-medium-replay` 跌至 `52.8%`（仅比随机 `52.4%` 高 `0.4 pp`，落后 `Same_Data_LCB 100.0%` 与 `TrajLCB 76.9%`），在 `cube-single` 与其余集成基线全部打平在 `25.0%`。提取轴即使在表现最好的 MuJoCo `medium-replay` 4 组中，`CFTA_AWR (44.95)` 亦显著落后于 `TD3_Noise_Smoothing_AWR (51.09)` 和 `Global_CrossFold_delta_star (49.00)`。
  - **非劣效护栏区（`hopper-medium-expert`）**：提取轴发生严重退化，**`CFTA_AWR = 6.16` vs `Fixed_beta_3.0 = 55.22` / `Fixed_beta_1.0 = 52.85`**（暴跌 ~47–49 分）；在稀疏操控 `cube-single` 上 **`CFTA_AWR = 0.00%` vs `Fixed_beta_3.0 = 40.00%`**（完全塌陷至 0%）。
- **Q3（Where It Fails / 机理定位）**：
  1. **选择轴失效根因**：虽然在合成无偏残差尾重排对照（Stage-0a A2）上 `CFTA` 达到 `AUROC = 1.000`（Bellman 类基线均 `~0.49`），但在真实离线 RL 18-Critic 池中，跨折审计相对 Bellman/FQE 基线（`10.7%–25.7%`）的全部收益几乎**完全来自轨迹切分异构集成尺子本身**（`Trajectory_Split_Ensemble_LCB = 56.83%`），在此之上叠加 KL 倾斜审计泛函仅带来 `+0.91 pp` 的噪声级变化（且方差更大：`±31.24%` vs `±25.31%`），并因跨族偏好（CQL vs IQL）在 `hopper-medium-replay` 上错杀高真分 IQL Critic。
  2. **提取轴失效根因**：逐状态 KL-LCB（$z=1.0$）在多模态混合数据（`hopper-medium-expert`）和稀疏奖励（`cube-single`）下因折间方差偏高而过度收缩 $\delta^*(s) \to 0.05$，将 AWR 退化为近均匀行为克隆，导致混合专家与稀疏目标任务严重塌陷。
  3. **Oracle 与 `ADAC` 物理审计失效区**：闭环 Goodhart 相关性在 `hopper-medium-expert`（`+0.900`）和 `cube-single`（`+0.902`）虽高，但在主证任务 `hopper-medium-replay` 上**符号反转（`-0.132`）**，主证 3 任务均值仅 `+0.418 < 0.50`；200 真状态 × 32 动作精确 1 步 MuJoCo 物理动力学（`state_restore_max_abs_err = 0.0`）未观察到系统性 ADAC 幻觉跃升（全 8 组均值 `ADAC-Mean jump = +0.0259`，`ADAC-Quantile jump = -0.0168`）。
- **Q4（实测独立样本量）**：
  - Stage-0a：2 套合成环境（Tabular MDP + 6D LQR）各 400 次 G27 零效应重复 + 100 个独立 MDP 残差尾重排配对 + 600 次 G37 切半孪生正对照。
  - Stage-0b：4 个公开任务 × 2 个互斥探针种子（`probe_seeds=[0, 1]`，未触碰 `holdout_seeds=[101, 202, 303]`）= 8 组完整独立运行；每组训练 18 个真实 MLP Critic（4 家族：IQL / CQL / TD3+BC / ADAC-Mean & ADAC-Quantile）、$M=4$ 轨迹切分异构审计尺子、4 成员同数据集成、12 离线选择器全量评估、17 臂同源底座策略提取及 200 真状态 × 32 动作精确 1 步物理审计。

---

## 一、Stage-0a 合成对照结果（100% PASS，证据文件 `stage0a_results.json`）

| 对照项 | 关键指标 | 结果 | 判定 |
|---|---|---|---|
| **A1 (G27 零效应 + 100× 仿射尺度不变性)** | Tabular MDP / 6D LQR 相对误差 `< 4e-6`；400 次重复 FPR = `0.045 / 0.040`；`tier1_harness` 200 次 FPR = `0.050` | `g27_null_calibration_ok = True` | **PASS** |
| **A2 (100 独立 MDP 等 MSE/等 Spearman 残差尾重排)** | `max|Δpop_MSE| = 6.66e-16`, `max|ΔSpearman| = 0.0076`；Bellman 基线 AUROC `0.444–0.507`；`CFTA` AUROC = **`1.0000`** | `baselines_blind_le_060 = True`, `cfta_auroc_ge_090 = True` | **PASS** |
| **A2-b (跨折同源系统误差边界披露)** | 同家族 CFTA 在 $\rho_{\text{shared}} \ge 0.75$ 跌至 `0.0`；异构尺子维持 `1.0` | 边界已诚实披露 | **PASS** |
| **A3 (G37 双侧有限样本孪生正对照)** | 600 次切半重复，`all_ci95 = [0.0058, 0.0261] <= 0.04`，`power_ci95 = [0.9939, 1.0000] >= 0.80` | `g37_release_ok = True` | **PASS** |

---

## 二、Stage-0b 真实公开离线 RL 结果（4 任务 × 2 种子 = 8 组，RTX 4090 D，证据文件 `stage0b_results.json`）

### 2.1 选择轴（12 臂离线选择器，Top-1 NFoO % / Spearman $\rho$）

| 选择器 | 全 8 组 Top-1 NFoO | 全 8 组 Excess vs Random | 全 8 组 $\rho$ | 主证 3 任务 (6 组) | `hopper-mr` | `walker2d-mr` | `hopper-me` (护栏) | `cube-single` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`CFTA` (Ours)** | **57.74 ± 31.24%** | +25.07 pp | +0.388 | 59.28% | 52.8% | **100.0%** | 53.1% | 25.0% |
| `CFTA_std` | 57.74 ± 31.24% | +25.07 pp | +0.400 | 59.28% | 52.8% | 100.0% | 53.1% | 25.0% |
| **`Trajectory_Split_Ensemble_LCB`** | **56.83 ± 25.31%** | +24.16 pp | **+0.426** | **59.44%** | 76.9% | 76.4% | 49.0% | 25.0% |
| `Bulk_Spearman_rho` | 51.85 ± 24.33% | +19.18 pp | +0.381 | 51.42% | 52.8% | 76.4% | 53.1% | 25.0% |
| **`Same_Data_Ensemble_LCB`** | 50.76 ± 41.71% | +18.08 pp | +0.213 | **67.10%** | **100.0%** | 76.3% | 1.7% | 25.0% |
| `Topk_Fold_Rank_Agreement` (3 行) | 40.62 ± 33.63% | +7.95 pp | +0.177 | 53.58% | 85.7% | 50.1% | 1.7% | 25.0% |
| `Random` | 32.67 ± 13.74% | +0.00 pp | +0.000 | 32.99% | 52.4% | 32.0% | 31.7% | 14.6% |
| `Bulk_TD_MSE` | 25.71 ± 34.79% | -6.96 pp | -0.347 | 25.83% | 0.0% | 2.5% | 25.4% | **75.0%** |
| `Q_Magnitude_Cap` | 25.71 ± 34.79% | -6.96 pp | -0.347 | 25.83% | 0.0% | 2.5% | 25.4% | 75.0% |
| `BVFT_PE` | 23.85 ± 18.02% | -8.82 pp | -0.197 | 29.15% | 40.7% | 9.2% | 8.0% | 37.5% |
| `PBV` | 21.07 ± 27.65% | -11.61 pp | -0.218 | 25.44% | 67.1% | 9.2% | 8.0% | 0.0% |
| `SBV` | 16.01 ± 18.06% | -16.66 pp | +0.217 | 12.55% | 31.4% | 6.3% | 26.4% | 0.0% |
| `FQE_OPS` (DOPE 1×) | 10.74 ± 11.35% | -21.93 pp | -0.348 | 8.89% | 20.1% | 6.5% | 16.3% | 0.0% |

### 2.2 提取轴（同源 4-Fold IQL Critic 底座，零 G8 泄露，归一化得分）

| 提取臂（共享同一 4-fold IQL Critic） | 全 8 组均值 | 主证 3 任务 (6 组) | MuJoCo `mr` (4 组) | `hopper-mr` | `walker2d-mr` | `hopper-me` (护栏) | `cube-single` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Fixed_beta_3.0`** | **35.54 ± 15.48** | 28.98 | 23.48 | 27.09 | 19.86 | **55.22** | **40.00** |
| **`Fixed_beta_1.0`** | **33.66 ± 16.70** | 27.26 | 30.90 | 32.66 | 29.13 | 52.85 | 20.00 |
| `TD3_Noise_Smoothing_AWR` | 27.28 ± 26.80 | **34.06** | **51.09** | **39.96** | **62.21** | 6.95 | 0.00 |
| `Fixed_KL_MPO_0.25` | 26.25 ± 12.03 | 25.34 | 33.00 | 29.44 | 36.56 | 28.98 | 10.00 |
| `Fixed_beta_0.3` | 25.74 ± 15.47 | 28.00 | 38.25 | 32.52 | 43.99 | 18.97 | 7.50 |
| `Global_CrossFold_delta_star` | 24.90 ± 26.65 | 32.66 | 49.00 | 36.70 | 61.29 | 1.62 | 0.00 |
| **`CFTA_AWR` (Ours)** | **24.02 ± 22.50** | 29.97 | 44.95 | 36.59 | 53.31 | **6.16** | **0.00** |
| `Uniform_LCB_lam1.0` | 23.76 ± 14.23 | 21.29 | 31.94 | 34.82 | 29.06 | 31.17 | 0.00 |
| `Trajectory_Split_MinQ_AWR` | 20.74 ± 15.03 | 21.59 | 32.39 | 35.70 | 29.08 | 18.17 | 0.00 |
| `Fixed_KL_MPO_1.0` | 18.31 ± 13.73 | 19.38 | 27.82 | 31.13 | 24.50 | 15.11 | 2.50 |

### 2.3 无偏闭环 Oracle 与精确 1 步 MuJoCo 物理 `ADAC` 审计

| 任务 | 候选池真分范围 (s0 / s1) | 闭环 `r(gap, overest)` (s0 / s1 / 均值) | `ADAC-Mean` 1 步跃升 | `ADAC-Quantile` 1 步跃升 |
|---|---|---:|---:|---:|
| `hopper-medium-replay` | `[11.2, 42.7]` / `[12.4, 44.8]` | `-0.143` / `-0.120` / **`-0.132`** | `+0.0034` | `+0.0676` |
| `walker2d-medium-replay` | `[4.4, 70.9]` / `[6.0, 66.1]` | `+0.342` / `+0.625` / **`+0.484`** | `+0.1140` | `+0.2114` |
| `hopper-medium-expert` (护栏) | `[2.0, 59.3]` / `[1.4, 72.3]` | `+0.904` / `+0.897` / **`+0.900`** | `+0.0240` | `+0.0321` |
| `cube-single-play-singletask-task1-v0` | `[0.0, 13.3]` / `[0.0, 26.7]` | `+0.918` / `+0.886` / **`+0.902`** | `-0.0377` | `-0.3783` |
| **全 8 组均值 / 主证 3 任务均值** | — | **`+0.5386` / `+0.4181`** | **`+0.0259`** | **`-0.0168`** |

---

## 三、回流线索（Leads）与止损建议

1. **止损决策**：`AR105-01 (CFTA)` 在 Stage-0b 真实公开离线 RL 基准上**三项核心立项门槛均未通过**（选择轴相对 `Trajectory_Split_Ensemble_LCB` 仅 `+0.91 pp`、主证 3 任务落后 `Same_Data_Ensemble_LCB` `-7.82 pp`；提取轴总分大幅落后 `Fixed_beta_3.0 / 1.0` 且护栏塌陷；主证 Oracle `r = +0.418 < 0.50` 且 1 步真实物理未见系统性 ADAC 幻觉），建议总管直接按 **STOP（诚实证伪）** 结项，不再浪费 Tier-2 算力。
2. **副产品科学观察（供后续独立选题参考，非本项延续）**：在真实多家族（IQL/CQL/TD3+BC/ADAC）离线 RL Critic 选择池中，经典 Bellman/OPE 选择器（`Bulk_TD_MSE`, `FQE_OPS`, `PBV`, `BVFT_PE`）均呈现**系统性负相关/严重排序反转**（Top-1 NFoO 仅 `10.7%–25.7%`，$\rho \in [-0.35, -0.20]$），而无需倾斜审计的轨迹切分异构集成 LCB 即可获得 `+24 pp` 超额收益。
