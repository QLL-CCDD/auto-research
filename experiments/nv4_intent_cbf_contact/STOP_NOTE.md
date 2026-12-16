> **[SAC 审计状态声明 · FALSIFIED_STOPPED]** 本课题 `NV4-02 (INTENT-CBF)` 已于 `2026-12-13` 经 `4090-A` 3D MuJoCo 7-DoF Franka Panda 严格 FP32 Tier-1（5 独立 seed 簇 × 30 唯一初态 = `n=150` CRN 配对局，耗时 `3179.9s`）实测诚实证伪止损：相对满配基线 `Force-Only CBF (2605.21138)` 净增益仅 **`+0.67 pp`（`p = 0.778`, 不显著）**，且冻结率 **`18.24% > 15%`**（高于 `Force-Only CBF` 的 `3.21%`），触及 Phase 4 免审直砍红线。严禁扩表或排入 Tier-2。

# NV4-02 (`INTENT-CBF`) Tier-1 诚实证伪止损报告

## 置顶：《冷水四问披露表》（实测结果：`results/nv4_intent_cbf_tier1_results.json`）

| 披露维度 | 实测法医数据（3D MuJoCo 7-DoF Panda, 严格 FP32 `allow_tf32=False`, `4090-A`） |
|---|---|
| **Q1. 满配真基线净增益** | `arm7_ours_intent_cbf_coupled_qp`：`Safe-SR = 51.33% ± 10.70%`、`Viol = 44.67%`（`Frag = 43.33%`, `Force = 1.33%`）、`Freeze = 18.24%`、`Intervene = 74.44%`。对比最强满配基线 `arm5_force_only_cbf_2605_21138`（`Safe-SR = 50.67% ± 8.94%`, `Viol = 48.67%`, `Freeze = 3.21%`, `Intervene = 28.50%`），净增益仅 **`+0.67 pp`（`G29` 5-seed 聚类 `t(4) = 0.302, p = 0.77805`, 95% CI `[-5.47, +6.81] pp`）**，未达 `+5.0 pp` 门槛且冻结率超过 `15%`。 |
| **Q2. 榜单分辨区与全臂拆解（`n=150` CRN）** | 黄金分辨区 `45%–51%`：`arm0_nominal = 3.33% (Viol 96.7%)`、`arm1_pure_dist = 0.0% (Frz 79.3%)`、`arm2_bd03_conformal = 0.0% (Frz 66.8%)`、`arm3_oscbf = 45.33% (ForceViol 10.7%, Frz 3.2%)`、`arm4_global_ke_{v10/v18/v28} = 0.0% / 30.67% / 48.00%`、`arm5_force_only = 50.67% (ForceViol 5.3%, Frz 3.2%)`、`arm6_seq_ablation = 49.33% (ForceViol 6.0%, Frz 16.8%)`、`arm7_ours = 51.33% (ForceViol 1.3%, Frz 18.2%)`。 |
| **Q3. 失效边界与物理死因（Where It Fails）** | ① 虽然 `INTENT-CBF` 确实将高刚度接触力超限从 `10.67% (OSCBF)` / `5.33% (Force-Only)` 压低至全场最低 **`1.33%`**，但在真实 3D 20Hz OSC 动力学下，**全部 7 种一阶速度避障 CBF 均出现 `43.33%` 易碎柱擦碰违约**（离散 50ms 控制延迟 + 7-DoF 末端惯性超调主导违约，淹没了接触力屏障的 `+4 pp` 局部优势）；② 预接触减速包络在靠近抓取位姿时与标称下降指令长期顶牛，将 `Freeze-Rate` 抬升至 `18.24%`（`Intervene = 74.44%`）；③ Part B（`2.1M` FP32 残差 RL）中 `cbf_rl_scalar` 因惩罚系数 `0.50` 过重被压至 `4.4% (Frz 74.2%)`，而 `ours_dual_slide_lr1e-04` 仅 `51.1%` 相对零训练基座 `51.3%` **零净增益**，严禁把基线压垮包装为胜利（`G24`）。 |
| **Q4. 最小切片样本量与独立性（`G6/G29`）** | `5` 个独立 seed 簇（`101/202/303/404/505`），每 seed `len(set(init_state_idx)) == 30`（总 `n=150` CRN 配对局），全部显著性与 CI 按 seed 簇 `df=4` 计算，0 伪重复。 |

## 处置结论
按 Phase 4 客观分流规则执行**免审直砍**（不占用冷水初审官配额），四表同步更新为 `FALSIFIED_STOPPED`，立即切入 Round 2 候选 **`NV4-06 (TOPO-MIS)`**。
