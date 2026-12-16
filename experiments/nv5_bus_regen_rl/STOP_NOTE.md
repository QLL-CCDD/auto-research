# NV5-04 (`BUS-REGEN-RL`) 止损复盘与法医尸检报告

> **[SAC 审计状态声明]** 本报告基于 Colab Tesla T4（严格 `torch.float32`, `allow_tf32=False`，全 11 臂同物理 GPU，3 独立 Seeds `101, 201, 301` × 48 配对初始态，总配对样本 `N=144`/切面，耗时 `2532.2s`）的完整实测 JSON [nv5_04_bus_regen_tier1.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv5_bus_regen_rl/results/nv5_04_bus_regen_tier1.json) 生成。因核心方法 `Ours_RegenBus_PPO` 相对最强基线与自身消融净增益均严格 `< +5.0 pp`（在 `g27_zero` 为 `-68.75 pp`、在 `main_mid_sag` 为 `-11.81 pp`、在 `ood_cold_severe_sag` 为 `0.00 pp`），依 Phase 4 客观分流规则执行**免审直砍（`L0_FALSIFIED`）**，未提交冷水初审官。

## 1. 全 11 臂 × 3 切面实测总表（3 Seeds × 48 配对态，`N=144`）

### 1.1 `g27_zero`（满电标称零压降负对照）
| Arm | SR% (mean±std) | Trip% | Fall% | MeanX (m) | PAPR | Regen (J) | RLS Err% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Classic_Trot_HwScale` | 1.4 ± 2.0 | 0.0 | 14.6 | 0.144 | 4.49 | 266.2 | 7.33 |
| **`Classic_Trot_WeightedKKT`** | **95.1 ± 2.6** | 0.0 | 3.5 | **0.921** | 6.01 | 256.2 | 7.35 |
| `Vanilla_Nominal_PPO` | 9.7 ± 13.8 | 0.0 | 32.6 | 0.017 | 4.28 | 232.6 | 7.30 |
| `Blind_DR_PPO_BestLR` | 0.0 ± 0.0 | 0.0 | 75.7 | -0.090 | 4.97 | 195.5 | 7.24 |
| `GRU_History_PPO_BestLR` | 0.0 ± 0.0 | 0.0 | 27.8 | 0.088 | 4.99 | 222.1 | 7.35 |
| `RMA_Adapt_PPO_BestLR` | 34.0 ± 46.7 | 0.0 | 29.2 | 0.532 | 67.13 | 252.2 | 7.33 |
| `SoftPenalty_PostHoc_EuclidKKT` | 0.0 ± 0.0 | 0.0 | 63.9 | -0.055 | 7.55 | 194.5 | 7.24 |
| `SE_RL_StopGrad_EuclidKKT` | 29.9 ± 40.8 | 0.0 | 0.7 | 0.579 | 3.98 | 260.0 | 7.21 |
| `Ours_StopGrad_Weighted_Abl` | 47.9 ± 34.4 | 0.0 | 4.9 | 0.600 | 4.49 | 258.9 | 7.28 |
| `Ours_NoRegen_Ablation` | 6.9 ± 8.4 | 0.0 | 0.7 | 0.363 | 4.03 | 225.8 | 7.38 |
| **`Ours_RegenBus_PPO`** | **26.4 ± 25.2** | 0.0 | 14.6 | 0.400 | 7.10 | 209.1 | 7.35 |

### 1.2 `main_mid_sag`（中度母线压降核心区）
| Arm | SR% (mean±std) | Trip% | Fall% | MeanX (m) | PAPR | Regen (J) | RLS Err% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Classic_Trot_HwScale` | 0.0 ± 0.0 | 100.0 | 0.0 | -0.055 | 5.43 | 110.6 | 1.07 |
| **`Classic_Trot_WeightedKKT`** | **11.8 ± 2.6** | **0.0** | 59.7 | 0.200 | 10.33 | 137.3 | 1.12 |
| `Vanilla_Nominal_PPO` | 0.0 ± 0.0 | 96.5 | 0.0 | -0.039 | 4.92 | 124.3 | 1.05 |
| `Blind_DR_PPO_BestLR` | 0.0 ± 0.0 | 72.2 | 27.8 | -0.042 | 5.50 | 144.3 | 1.06 |
| `GRU_History_PPO_BestLR` | 0.0 ± 0.0 | 84.7 | 15.3 | -0.061 | 6.91 | 111.0 | 1.05 |
| `RMA_Adapt_PPO_BestLR` | 0.7 ± 1.0 | 41.0 | 39.6 | 0.038 | 42.18 | 160.4 | 1.09 |
| `SoftPenalty_PostHoc_EuclidKKT` | 0.0 ± 0.0 | 0.0 | 70.8 | -0.026 | 60.52 | 148.1 | 1.15 |
| `SE_RL_StopGrad_EuclidKKT` | 0.0 ± 0.0 | 0.0 | 4.9 | 0.207 | 1.93 | 246.1 | 1.07 |
| `Ours_StopGrad_Weighted_Abl` | 4.9 ± 6.9 | 0.0 | 16.7 | **0.300** | **1.86** | **244.5** | 1.05 |
| `Ours_NoRegen_Ablation` | 0.0 ± 0.0 | 0.0 | 39.6 | 0.155 | 70.70 | 155.0 | 1.16 |
| **`Ours_RegenBus_PPO`** | **0.0 ± 0.0** | **0.0** | 30.6 | 0.228 | 13.80 | 169.5 | 1.12 |

### 1.3 `ood_cold_severe_sag`（2.3× 寒冬严重压降 OOD）
- 全 11 臂 `SR = 0.0%`；无投影基线 `Trip = 39.6%–100.0%`，投影臂 `Trip = 0.0%`；`Ours_StopGrad_Weighted_Abl` 将摔倒率从 `Classic_Trot_WeightedKKT` 的 `83.3%` 降至 `11.1%`（`PAPR = 1.66`），而 `Ours_RegenBus_PPO` 摔倒率反升至 `78.5%`（`PAPR = 25.58`）。

## 2. 配对 McNemar 与 Cluster-Bootstrap 95% CI 关键结论
- `g27_zero`：`Ours_RegenBus_PPO` vs `Classic_Trot_WeightedKKT` = **`-68.75 pp`**（`95% CI [-75.69, -61.11], W/L=2/101, p=0.000000`）；vs `Ours_StopGrad_Weighted_Abl` = **`-21.53 pp`**（`95% CI [-29.86, -13.19], W/L=30/61, p=0.001517`）。
- `main_mid_sag`：`Ours_RegenBus_PPO` vs `Classic_Trot_WeightedKKT` = **`-11.81 pp`**（`95% CI [-17.36, -6.94], W/L=0/17, p=0.000015`）；vs `Ours_StopGrad_Weighted_Abl` = **`-4.86 pp`**（`95% CI [-8.33, -2.08], W/L=0/7, p=0.015625`）。
- `ood_cold_severe_sag`：全臂 `0.0%`（`delta = 0.00 pp`）。

## 3. 核心法医证伪结论（可复用教训）
1. **算法假设直接证伪（印证 Markgraf TMLR 2026 `arXiv:2509.12833`）**：在 12-DoF 真实四足动力学下，叠加欧姆平方根重参数化 + 反混叠罚项 + 双空间 Critic 的 `Ours_RegenBus_PPO` 在全部三个切面显著劣于更简单的 `Ours_StopGrad_Weighted_Abl`（`-21.53 pp` / `-4.86 pp`，且严重压降区摔倒率 `78.5%` vs `11.1%`），说明复杂反混叠耦合项引入了强烈优化干扰。
2. **单环境步数预算与四足步态探索瓶颈**：在 12,000 步单环境训练预算下，所有残差 RL 臂甚至在满电 `g27_zero` 都未能恢复开环 `Classic_Trot_WeightedKKT (95.1%)` 的推进稳定性（最高仅 `47.9%`），证明 12-DoF 腿足控制若未用大规模 VectorEnv 训至平台期，极易因探索破坏基线步态；同时在 `120W` 极端寒冬压降下净可用推进功率不足，全臂 `SR = 0.0%`。
3. **有效物理沉淀**：免撞墙在线电池阻抗 RLS（实测压降预测误差 `1.05%–1.25%`）与支撑加权双边 KKT 投影层确实将 BMS 断电率由 `100%` 精确压至 `0.0%`，并显著降低 PAPR（`10.33 → 1.86`）与 OOD 摔倒率（`83.3% → 11.1%`），但未能转化为超过 `Classic_Trot_WeightedKKT` 与 `StopGrad` 的净成功率优势。依铁血纪律立即 `L0_FALSIFIED` 止损收口，转入 `NV5-05` 下一棒探索。
