> [SAC 审计状态声明] ⛔ 已证伪 / 止损（FALSIFIED_STOPPED）— `NV5-02 (LIMIT-SURF-RL)` 在 Colab NVIDIA L4（Strict FP32, `allow_tf32=False`）3D MuJoCo 3.1.6 实测中，Seed 101 在 `main_eccentric_jump` 上 `Ours_LimitSurf_RL` 仅 `6.2%` (`Spin=79.7%`)，远逊于经典控制钢人 `Classic_PID_IntegralYaw_BestGain` (`53.1%`, `-46.88 pp, p=0.0`) 及自身无遗忘消融 `Ours_NoForgetting_LimitSurf` (`26.6%`)，触发 `Fuse-1` 早停省卡；所有纯从零裸训 RL 臂（6%–27%）均未通过 3 行经典积分 PID 钢人，按 Phase 4 客观分流免审直砍。

# NV5-02 (`LIMIT-SURF-RL`) Tier-1 止损复盘记录（STOP_NOTE）

- **Idea ID**：`NV5-02`
- **代号**：`LIMIT-SURF-RL`（免力传感尺度不变射影极限面在线遗忘 RLS × 压力中心运动锥对齐连续 SAC）
- **运行平台与作业**：Colab NVIDIA L4（22.5 GB，严格 `torch.float32`, `allow_tf32=False`），总耗时 `3115.0s`（Seed 101 触发 `Fuse-1` 早停）
- **结果文件**：`experiments/nv5_limit_surf_rl/results/nv5_02_limit_surf_tier1.json`
- **脚本文件**：`experiments/nv5_limit_surf_rl/run_tier1.py`
- **裁决**：**`FALSIFIED_STOPPED`（Fuse-1 早停，免审直砍）**

## 1. 核心实测结果表（Seed 101 × 64 独立配对初始态/切面，Strict FP32）

| 对比臂 | `g27_zero` SR | `main_eccentric_jump` SR (Spin / CoP MAE) | `ood_mass_friction` SR (CoP MAE) |
|---|---|---|---|
| `Classic_GeoCenter_PD` | `96.9%` | `3.1%` (`84.4%` / `12.45mm`) | `3.1%` (`13.68mm`) |
| **`Classic_PID_IntegralYaw_BestGain` (`ki=1.3`)** | **`100.0%`** | **`53.1%`** (`43.8%` / `8.64mm`) | **`46.9%`** (`10.25mm`) |
| `Vanilla_Nominal_SAC` | `100.0%` | `6.2%` (`71.9%` / `10.93mm`) | `10.9%` (`14.13mm`) |
| `Blind_DR_SAC_BestLR` (`lr=1e-3`) | `92.2%` | `12.5%` (`60.9%` / `12.94mm`) | `18.8%` (`10.96mm`) |
| `GRU_History_SAC_BestLR` (`lr=1e-3`) | `92.2%` | `12.5%` (`70.3%` / `12.99mm`) | `6.2%` (`14.56mm`) |
| `RMA_Adapt_SAC_BestLR` (`lr=3e-4`) | `1.6%` | `9.4%` (`46.9%` / `12.97mm`) | `1.6%` (`14.23mm`) |
| `OneShot_SysID_MLP_SAC` | `15.6%` | `12.5%` (`64.1%` / `13.41mm`) | `3.1%` (`14.37mm`) |
| **`Ours_NoForgetting_LimitSurf` ($\lambda=1.0$)** | `82.8%` | **`26.6%`** (`50.0%` / **`8.07mm`**) | **`21.9%`** (**`8.80mm`**) |
| `Ours_NoMotionConeFrame` | `20.3%` | `6.2%` (`67.2%` / `12.21mm`) | `1.6%` (`13.37mm`) |
| **`Ours_LimitSurf_RL` ($\lambda=0.80$)** | `79.7%` | `6.2%` (`79.7%` / `9.99mm`) | `20.3%` (`12.05mm`) |

## 2. 科学归因与血泪教训（直接反哺 `NV5-03 CAPSTAN-UNSNAG-RL`）

1. **射影极限面物理机理本身在学习臂内部有效，但遗忘因子 $\lambda=0.80$ 造成动作参考系高速抖动**：
   - 在全部 8 个学习臂中，`Ours_NoForgetting_LimitSurf`（$\lambda=1.0$）取得最低 CoP 辨识误差（`g27 1.40mm`, `main 8.07mm`, `ood 8.80mm`）与最高学习臂成功率（`main 26.6%` vs `Blind_DR / GRU 12.5%`, `+14.1 pp`；`ood 21.9%` vs `GRU 6.2%`）；
   - 一旦把 $\lambda$ 降至 `0.80` 并直接驱动推点参考系前馈，瞬时估计抖动叠加 SAC 探索噪声导致严重打转崩溃（`Spin = 79.7%`）。
2. **从零裸训 30k 步连续 SAC 无法击败带稳定反馈骨架的 3 行经典积分 PID 钢人（`53.1%`）**：
   - 教训：在物理接触控制中，**绝不再让小预算 SAC 从零学低层伺服轨迹**；下一棒 `NV5-03 (CAPSTAN-UNSNAG-RL)` 将在统一连续任务空间轨迹/安全层骨架上叠加**策略级/残差级连续 RL**，且选定**经典张力阈值钢人物理上存在不可调和 Pareto 死锁（硬线低摩擦超时 vs 软线高摩擦 Capstan 绷断）**的真实物理难题！
