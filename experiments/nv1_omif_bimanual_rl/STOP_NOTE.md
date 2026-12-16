> **[SAC 审计状态声明]** 本课题 `NV1-08`（`OMIF-RL`）于 `2026-12-13` 在 `4090-D` 真实 3D `robosuite TwoArmPegInHole`（严格 `torch.float32`, `allow_tf32=False`）Tier-1 实测中净增益 `<= 0.0 pp`（`< +5.0 pp` 止损线），按 Phase 4 客观分流规则免审直砍，正式标记为 **`L0_FALSIFIED` (`FALSIFIED_STOPPED`)**，严禁继续扩表耗卡。

# STOP_NOTE — NV1-08 (`OMIF-RL`) 诚实证伪止损报告

## 《冷水四问披露表》

| 问题 | 实测诚实披露（`results/nv1_omif_tier1_results.json`, RTX 4090 严格 FP32） |
|---|---|
| **Q1. 满配真基线净增益** | Seed 0（全 6 臂完成，每臂 `n=50` 唯一初始态）：`A5_ours_omif_sac` Nominal **`0.0%`** (`ret=148.28`) vs 最佳 3-LR `Indep-SAC` **`0.0%`** (`ret=147.93`, Seed 1 达 `2.0%`) vs `Veto1-SingleArm` **`0.0%`** (`ret=144.52`)；`2.5×` 高摩擦套件 `A5_ours` **`0.0%`** (`ret=147.48`) 落后于 `Veto1` **`2.0%`** 与 `B4_ortho_ungated` **`2.0%`**。**净增益 $\Delta_{\text{net}} = 0.0\text{ pp}$ (Nominal) / $-2.0\text{ pp}$ (High-Friction)**，未过 `+5.0 pp` 门禁，立即止损。 |
| **Q2. 榜单余量与套件拆解** | 全部 6 臂在 `TwoArmPegInHole` `40,000` 步 (`UTD=0.5`) 下均停留在接近奖励平台（`ret ~ 144–148`，成功率 `0%–2%`），未进入 `25%–75%` 黄金分辨区。 |
| **Q3. 失效边界（Where It Fails）** | ① 在 12-DoF 非固连双臂空中插孔（需先完成毫米级 6-DoF 姿态对准再插入）中，Uchiyama 绝对-相对正交基与距离门控相对缩放未能打破纯在线 RL 的探索稀疏瓶颈，与独立 12-DoF LN-SAC 几乎重合；② 第 11 单元因 `SubprocVecEnv` 未显式关闭主进程 `Pipe` fd 触发 `Errno 24 Too many open files` 退出（已在后续脚本中根治为单常驻进程池复用），但前 10 单元已充分暴露零增益事实，无需复跑。 |
| **Q4. 最小切片样本量与一致性** | 已完赛 10 组每组均经代码实核 `unique_init_states = 50/50`、`determinism_verified = True`（100% 确定性复测一致）。 |

## 沉淀教训（直接指导下一棒 `NV1-01`）
1. **上全套 6 臂前必做 2 分钟单臂分辨区校准探针**：确保所选公开 3D 基准与训练步数能让标准满配 LN-SAC 确实落在 `25%–75%` 黄金分辨区，杜绝全员 `0%` 无分辨试跑。
2. **向量环境池全程单例复用 + 显式关闭 Pipe fd**：避免多臂多 seed 反复 `spawn` 导致文件描述符累积。
