# STOP_NOTE — NV1-26 (`MSH-SAC`)

> **[SAC 审计状态声明]** 本止损结论基于 `4090-D`（NVIDIA GeForce RTX 4090 24GB，严格 `torch.float32` + `allow_tf32=False`）真实 3D `FetchPush-v4` 稀疏奖励 4 阶段非平稳接触漂移实测（Seed 0 完整 9 臂 × 120k 步，总耗时 `7,656.7s`，触发内置 `Fuse-1` 熔断提前终止 Seed 1；全臂 `unique_init_states=50/50`, `determinism_verified=True`，详见 [`nv1_msh_replay_tier1_results.json`](results/nv1_msh_replay_tier1_results.json)）。因全臂 Stage 0 均落入地板（`2.0%–4.0%`）且模态权重日志暴露根本方法论缺陷，按 Phase 4 客观分流规则**免审直砍止损**。

## 1. 《冷水四问》实测披露表

| 维度 | 实测结论 |
|---|---|
| **Q1. 净增益 $\Delta_{\text{net}}$** | `A6_ours_msh_t2_sac` 漂移后平均成功率 `PostShift_AUC = 3.47%`（Fast `3.00%`）vs `B1_uniform_lr1e3 = 4.00%`（`-0.53 pp`）、`B5_deer_global_err = 4.00%`（`-0.53 pp`）、`B4_oracle_flush = 3.73%`（`-0.26 pp`）。全臂均处于 `2%–4%` 地板区，触发 `Fuse-1` 熔断。 |
| **Q2. 分辨区与统计量** | Seed 0 全部 9 臂 × 20 评测检查点 × 50 唯一初态（每臂 1,000 评测局，共 9,000 局），无一臂突破 `10%` 门槛，未进入 `25%–75%` 有效分辨区。 |
| **Q3. 失效边界与暴露的深层理论缺陷** | ① **基线分辨区失配**：纯手写 `SAC+HER` 在稀疏 `FetchPush-v4` 上 30k 步（无预标定超参）无法起飞；② **更致命的 3D 机理反例（Policy Covariate Shift × Free-Space Small-Variance Inversion）**：日志诊断明确显示，即使在平稳零漂移的 `S0_Nominal_G27` 30k 步，在线滑窗动力学模型在旧策略访问过的自由空间状态上发生遗忘，被极小的自由空间方差分母 $\hat{\Sigma}_{\text{free}}^{-1}$ 放大成虚假 $T^2$ 警报，导致 `S0_free_w = 0.3989`（误杀 60% 合法自由空间样本），反而低于 `S0_con_w = 0.6763`；而在 `S3` 工况复现时 `S2_con_w = 0.876` 反而高于 `S1_con_w = 0.707`。这证明 1D 玩具假设在 3D 在线策略分布漂移下不成立。 |
| **Q4. 完整性与熔断省卡** | Seed 0 全 9 臂完整落盘，`Fuse-1` 自动熔断省下 Seed 1 ~2.1h GPU 算力；`4090-D` 管理台记录已结清。 |

## 2. 下轮硬改进纪律
1. **先 3 分钟标定分辨区，再发全臂**：任何新课题上多臂长跑前，先单臂实测确认裸基线稳定落在 `30%–70%` 黄金分辨区；
2. **告别在线神经动力学模型重加权**：转向**零动力学模型、零额外网络参数、零样本稀释**的纯理论-控制核心算子（Cycle 5 候选 `NV1-28` 接触停时自适应多步 Bellman 算子）。
