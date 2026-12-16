> **[SAC 审计状态声明 · FALSIFIED_STOPPED]** 本课题 `NV4-06 (TOPO-MIS)` 已于 `2026-12-14` 经 Colab NVIDIA L4 3D MuJoCo 7-DoF Franka Panda 严格 FP32 Tier-1（`N_ref=1,600` 独立参考真值 + `10` 独立 seed 簇 × `240` 局 × `7` 臂 = `16,800` 局，耗时 `3079.44s`）实测诚实证伪止损：虽全面击败 4 个前沿自适应 AIS 基线（相对 `SAIS rho=0.15` 最稀有模态 MSE 缩减 `4.22×`、相对 `CFI-GMM 2610.07485` 缩减 `2.97×`、相对 `Unimodal CE-AIS` 缩减 `1.86×`），但在 `6D` 参数空间与 `p_rarest = 1.81%` 条件下，相对零复杂度平凡基线 **`arm0_naive_mc`** 全模态发现率增益 `+0.0 pp (p=1.0)`、最稀有模态 MSE 缩减比 **`0.97×`**（`Rel-RMSE 0.5306 vs 0.5213`），触发 Phase 4 `Veto-1` 免审直砍红线。严禁扩表或排入 Tier-2。

# NV4-06 (`TOPO-MIS`) Tier-1 诚实证伪止损报告

## 置顶：《冷水四问披露表》（实测结果：`results/nv4_topo_mis_tier1_results.json`）

| 披露维度 | 实测法医数据（Colab L4, 3D MuJoCo 7-DoF Panda, 严格 FP32 `allow_tf32=False`） |
|---|---|
| **Q1. 相对最强与平凡基线净增益** | Stage 0 参考真值（`N_ref=1,600`）：`p_global = 12.31% ± 0.82%`、`p_modes = [8.50% (Slip), 1.81% (Fragile Obs), 2.44% (Force Spike)]`。`arm5_ours_topo_mis` 取得 `all_disc = 100%`、`global_rel_rmse = 0.1710`（偏差 `+0.0014`）、`rarest_rel_rmse = 0.5306`，虽大幅击败 `SAIS rho=0.15 (1.0896, 4.22×)`、`SAIS rho=0.25 (0.7442, 1.97×)`、`CFI-GMM (0.9151, 2.97×)`、`Unimodal CE-AIS (0.7234, 1.86×)` 与严重有偏的 `ROBOGATE (7.3108, 189.8×)`，但**未能击败 `Veto-1` 平凡基线 `arm0_naive_mc`（`all_disc = 100%`, `global_rel_rmse = 0.1758`, `rarest_rel_rmse = 0.5213`, MSE 缩减比仅 `0.97×`）**。 |
| **Q2. 榜单分辨区与统计口径（`G27/G29`）** | Stage -1 `G27` 零偏合成核查通过（`abs_bias = 7.4e-5`, `bounded_eb_95ci_cov = 1.0`）；Stage 1 全部检验按 `R = 10` 个独立 seed 聚类（`df = 9`）计算，所有臂共享严格 CRN Round-0 初始抽样池；`TOPO-MIS` 实测 `ci_eb_global_cov = 1.0`, `ci_eb_rarest_cov = 1.0`（vs `SAIS15 ci_t_global_cov = 0.60`, `CFI-GMM ci_t_rarest_cov = 0.80`）。 |
| **Q3. 失效边界与核心数学死因（Where It Fails）** | **核心发现（催生 Round 3 `SUBSPACE-MIS`）**：在 `d = 6` 维连续物理参数空间下，每个接触失效模态实则仅由 1–2 个物理主方向主导；全维高斯提案（`SAIS / CFI-GMM / CE-AIS / TOPO-MIS`）在其余 `d-1` 个无关维度上拟合有限样本（60–180 局）均值与方差，导致乘性似然比 $W = \prod_{j=1}^d p_0(x_j)/q(x_j)$ 产生维度噪声方差膨胀，在 `p ~ 1.8%` 时直接抵消了重要性偏置收益（全维 AIS 甚至不如原生 MC！）。 |
| **Q4. 最小切片样本量与独立性（`G6/G29`）** | `N_ref = 1,600` 独立真值 + `R = 10` 独立 seed 簇 × `B = 240` 唯一样本/臂（共 `18,400` 局真实 3D MuJoCo 物理仿真），0 伪重复。 |

## 处置结论
按 Phase 4 客观分流规则执行**免审直砍**（不占用冷水初审官配额），经 `ledger_cli.py stop` 更新四表为 `L0_FALSIFIED (VETO1_TRIVIAL_BEATEN)`，立即基于上述真 3D 物理死因开启 Round 3 降维子空间突破线。
