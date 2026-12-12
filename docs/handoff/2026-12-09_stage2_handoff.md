> 📌 **[历史过程文档声明 (2026-12-12)]**：本文件为早期探索/规划过程稿；全仓所有 35 题实时权威结论请一律以唯一事实源 [`docs/ideas/master_idea_ledger.json`](../ideas/master_idea_ledger.json) 与 [`docs/MASTER_IDEA_LEDGER.md`](../MASTER_IDEA_LEDGER.md) 为准。

# Stage 2 深度实验收尾交接文档与 Stage 3 顶会冲刺路线（2026-12-09）

> **阶段结论**：`VAL-01` 与 `VAL-02` 已在 `4090-A` 上全部完成 **Stage 2 + Stage 2b 深度多 seed 实证验证与定向理论消融**，双双强势打穿门禁 **`G2`**，正式晋级 **`SCALING_TO_BENCHMARK`（Stage 3）**！

---

## 1. 本阶段新增与交付清单

| 类别 | 文件路径 | 说明 |
|---|---|---|
| `VAL-01 Stage 2` 主代码 | [`experiments/exp01_restoring_field_blindspot/run_stage2_velocity_ctrc.py`](../../experiments/exp01_restoring_field_blindspot/run_stage2_velocity_ctrc.py) | 2D + 6-DoF (42D obs) × Clean/Shortcut × 10 配置（MLP/Chunk/Flow）× 3 seeds + Exact RACE / OMN / H-TRS |
| `VAL-01 Stage 2b` 消融代码 | [`experiments/exp01_restoring_field_blindspot/run_stage2b_ot_identity_ablation.py`](../../experiments/exp01_restoring_field_blindspot/run_stage2b_ot_identity_ablation.py) | Proposition 1（OT 速度场中点缩放恒等式）三阶对照验证 |
| `VAL-01 Stage 2` 报告与数据 | [`results_stage2/summary_stage2.md`](../../experiments/exp01_restoring_field_blindspot/results_stage2/summary_stage2.md) \| [`metrics_stage2.json`](../../experiments/exp01_restoring_field_blindspot/results_stage2/metrics_stage2.json) \| [`metrics_stage2b_ot_ablation.json`](../../experiments/exp01_restoring_field_blindspot/results_stage2/metrics_stage2b_ot_ablation.json) | 324 checkpoints 完整数据、RACE 官方 6 项指标与三阶 OT 消融 |
| `VAL-02 Stage 2` & `2b` 代码 | [`run_stage2_online_rl_nscs.py`](../../experiments/exp02_latent_bottleneck_collapse/run_stage2_online_rl_nscs.py) \| [`run_stage2b_calibrated_nscs.py`](../../experiments/exp02_latent_bottleneck_collapse/run_stage2b_calibrated_nscs.py) | 空间分解自校准 NSCS + 带噪 Verifier TTS + 真实无 Oracle 在线 PPO（DSRL / ResiP / NSCS-RL）+ 6-DoF 24D/36D 坍缩谱 |
| `VAL-02 Stage 2` 报告与数据 | [`results_stage2/summary_stage2.md`](../../experiments/exp02_latent_bottleneck_collapse/results_stage2/summary_stage2.md) \| [`metrics_stage2.json`](../../experiments/exp02_latent_bottleneck_collapse/results_stage2/metrics_stage2.json) \| [`metrics_stage2b_calibrated.json`](../../experiments/exp02_latent_bottleneck_collapse/results_stage2/metrics_stage2b_calibrated.json) | 三大战场（去 Oracle TTS / 真实在线 PPO / 6-DoF 全 5 约束轴）完整实证 |
| 看板与经验手册 | [`docs/pools/validation_problem_pool.md`](../pools/validation_problem_pool.md) \| [`docs/PLAYBOOK.md`](../PLAYBOOK.md) \| [`README.md`](../../README.md) | 状态机双晋级 `SCALING_TO_BENCHMARK`；经验手册追加 §6 经验 8–11 |

---

## 2. 双课题深度对决与 Stage 3 优先排序决策

按 `PLAYBOOK §4` 的顶会中稿率与 AI 审稿评分模型，对已双双通过 `G2` 的两个课题做冷静横向对比：

| 评估维度 | **VAL-01（法向恢复力盲区：`TRS` + `v-CTRC`）** | **VAL-02（瓶颈零空间坍缩：`NSCS`）** |
|---|---|---|
| **问题新意与陌生感** | ⭐⭐⭐⭐⭐ 用控制论流形法向恢复导数直击 `RACE` (2611.05838) 亲口承认的盲区 | ⭐⭐⭐⭐⭐ 用 $J_z(s)$ 瓶颈坍缩谱直击 CoRL'25 Oral `DSRL` 亲口承认的头号局限 |
| **理论与机理严密性** | **⭐⭐⭐⭐⭐** 已具备 **Proposition 1（OT 速度场中点缩放恒等式）** + 三阶铁证消融 + 证伪传统 Jacobian 正则（`-0.88` 负相关） | ⭐⭐⭐⭐☆ 坍缩谱机制极其震撼（2D `15.5×`，6-DoF 5 轴全坍缩），但自由空间单支区需叠加各向异性比门控进一步压零 |
| **对强基线的绝对压制力** | **⭐⭐⭐⭐⭐ 无短板全胜**：三大架构 `+45% ~ +88%`；324 ckpts 选模 `99.3% vs RACE 82.7%`（nRegret ↓112×） | ⭐⭐⭐⭐☆ 全面压制 `Best-of-N` & `DSRL`（`0% → 90%+`），但对比全空间 `ResiP` 属于“保多模态/高样本效率/低方差”权衡，需选能凸显保留预训练先验价值的真实 3D 基准 |
| **Stage 3 扩展速度与算力成本** | **极快（1–2 天单卡）**：`TRS` 纯离线 0 仿真，`v-CTRC` 仅需给现成 Diffusion Policy / Flow / ACT 仓库加 5 行 loss 即可在 RoboMimic / LIBERO / `a2r` 上出全套主表 | **中等（2–4 天单卡）**：需跑真实 3D 预训练扩散策略的在线 RL（`DSRL` + `ResiP` + `NSCS-RL`）对比曲线与动态避障/多模态保真评测 |
| **AI 审稿人预期得分** | **8.5–9.0 / 10（高分目标(待审) / Oral 潜质）** | **8.0–8.5 / 10（Accept / Oral 潜质，补强 3D 真在线 RL 后极强）** |

### 🎯 明确推荐决策
1. **🥇 立刻以 `VAL-01` 作为第一主力推进 Stage 3（最快成稿冲顶会！）**：
   - **论文工作标题（暂拟）**：*Beyond On-Manifold Error: Transverse Restoring Fields for Zero-Simulation Policy Selection and Regularization*
   - **Stage 3 三步冲刺（预计 1–2 天单卡即可收齐顶会主表）**：
     1. 接入公认 3D 基准（优先 **RoboMimic `Square` / `Can` / `Lift` + `ToolHang`** 或 **LIBERO / `a2r` 接触密集插入任务**，搭配标准 Diffusion Policy / Flow Policy / ACT）；
     2. **离线选模主表**：在跨架构/跨训练阶段/跨数据污染的 3D checkpoint 池上，按 `RACE` 官方 6 项指标证明 `TRS` 系统性击败 `Val Loss` / `Action MSE` / `OMN` / `Exact RACE`；
     3. **5 行 `v-CTRC` 训练主表 + 消融表**：在低维状态 & 视觉编码器（冻结或端到端视觉表征近邻挖掘）下证明 5 行 `v-CTRC` 提升 3D 扰动闭环成功率，并给出 Proposition 1 的 3D 复现消融。
2. **🥈 `VAL-02` 保持第二梯队紧随其后（做第二篇独立顶会论文！）**：
   - **论文工作标题（暂拟）**：*Bottleneck Null-Space Collapse: Characterizing and Overcoming the Steerability Ceiling of Generative Robot Policies*
   - **Stage 3 关键抓手**：在 **RoboMimic `Square` / `Peg-in-Hole`** 上对真实预训练 Diffusion Policy 测量全相位 $J_z(s)$ 奇异值坍缩谱，并升级为**各向异性比联合门控 `NSCS-RL`**，与官方 `DSRL`、`ResiP` 在「接触偏移 + 自由空间多模态保真/避障」3D 任务上同台对决！

---

## 3. 下一会话接续指引
- 严禁触碰仓库内另一并行会话的 `ideas/idea01~04` 与 `docs/FOUR_TRACKS_DASHBOARD.md`。
- 下一会话启动时直接确认用户是否同意 **优先推进 `VAL-01` Stage 3（选定 RoboMimic 还是 `a2r` / LIBERO 作为首个 3D 基准）**，或并行开启 `VAL-01` + `VAL-02` 的 3D 基准对接。
