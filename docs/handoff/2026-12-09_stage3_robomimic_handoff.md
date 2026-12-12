> 📌 **[历史过程文档声明 (2026-12-12)]**：本文件为早期探索/规划过程稿；全仓所有 35 题实时权威结论请一律以唯一事实源 [`docs/ideas/master_idea_ledger.json`](../ideas/master_idea_ledger.json) 与 [`docs/MASTER_IDEA_LEDGER.md`](../MASTER_IDEA_LEDGER.md) 为准。

# Stage 3 首轮真实 3D 基准（Stanford RoboMimic 7-DoF Franka Panda）交接文档（2026-12-09）

> **本阶段里程碑**：零污染隔离部署 `robosuite==1.4.1` + `mujoco==3.1.6` + Stanford 官方 `Lift / Can / Square` 3D 人类演示数据（15/15 物理回放精确对齐，误差 `~1e-7`），并在 **100% 原版真实 3D MuJoCo 7-DoF Franka Panda** 上完成了 `VAL-01`（52 ckpts, 4,992 真实 3D 回合）与 `VAL-02`（5,426 步真实 3D 成功轨迹全相位 $J_z(s)$ 坍缩谱 + 3D 在线 RL 压测）双线首轮 3D 实证，并产出 **`VAL-01` 投稿级论文骨架与模拟 AI 审稿自检**！

---

## 1. 本阶段核心产物清单

| 模块 | 文件路径 | 核心价值 |
|---|---|---|
| 共享 3D 并行引擎 | [`experiments/common/robomimic_vec_env.py`](../../experiments/common/robomimic_vec_env.py) | 16 进程 `spawn` 常驻 MuJoCo 向量化评测器（`hard_reset=False` 零并发冲突、零额外显存） |
| `VAL-01 Stage 3` 代码与报告 | [`run_stage3_robomimic_3d.py`](../../experiments/exp01_restoring_field_blindspot/run_stage3_robomimic_3d.py) \| [`summary_stage3.md`](../../experiments/exp01_restoring_field_blindspot/results_stage3/summary_stage3.md) \| [`metrics_stage3_h2_s0.json`](../../experiments/exp01_restoring_field_blindspot/results_stage3/metrics_stage3_h2_s0.json) | 100% 原版真实 3D `Can + Square` 主实验（已补入 `DRG / DRG_lin` 指标代码供下轮 3-seed 直跑） |
| **`VAL-01` 论文骨架与模拟审稿** | [`docs/manuscripts/val01_paper_blueprint.md`](../manuscripts/val01_paper_blueprint.md) | 完整顶会论文架构（Proposition 1 & 2、Table 1–6、Round-1 模拟 AI 审稿 5 大攻击点与封死方案） |
| `VAL-02 Stage 3` 代码与报告 | [`run_stage3_robomimic_3d_nscs.py`](../../experiments/exp02_latent_bottleneck_collapse/run_stage3_robomimic_3d_nscs.py) \| [`summary_stage3.md`](../../experiments/exp02_latent_bottleneck_collapse/results_stage3/summary_stage3.md) \| [`metrics_stage3_robomimic_3d.json`](../../experiments/exp02_latent_bottleneck_collapse/results_stage3/metrics_stage3_robomimic_3d.json) | 真实 3D 7-DoF Franka Panda `Can + Square` 全相位 $J_z(s)$ 奇异值坍缩谱 + 3D 在线 RL 诚实诊断 |
| 看板与经验手册 | [`validation_problem_pool.md`](../pools/validation_problem_pool.md) \| [`PLAYBOOK.md`](../PLAYBOOK.md) \| [`README.md`](../../README.md) | 追加 Stage 3 实战经验 12–15，更新双池状态 |

---

## 2. 下一轮（Stage 3b：定稿冲刺）精确执行计划

> **当前硬件说明**：本轮结束时 `4090-A` 上已有 3 个同事重型 Isaac Sim 路径追踪渲染作业（占 81% 内存与 88% GPU），其余节点亦有任务运行，故本轮干净释放全部 GPU 登记与后台任务、就地沉淀全部 3D 一手成果，待空卡释出后无缝开启 Stage 3b！

1. **🥇 `VAL-01 Stage 3b`（预计 1.5–2h 单张空卡，直接凑齐 RSS / CoRL / ICLR 投稿级全套主表！）**：
   - 在 `run_stage3_robomimic_3d.py` 中统一所有架构的离线评测单发/EMA 口径（修复跨 Flow 与 Non-Flow 的尺度漂移）；
   - 补跑 **`Lift`（3 seeds）+ `Can`（seeds 1, 2）+ `Square`（seeds 1, 2）**，合成 3 大 RoboMimic 3D 基准 × 3 seeds 完整均值 ± 标准差主表（Table 3–5）；
   - 补跑 1 项 **视觉输入基准**（如 RoboMimic `Can-Image` 或 `PushT-Image` + 冻结 DINOv2/ResNet 特征挖掘汇聚对，填满 Table 6），即可正式动笔撰写投稿正文！
2. **🥈 `VAL-02 Stage 3b`（对标 CoRL 2025 Oral `DSRL` 官方配方）**：
   - 将 `run_stage3_robomimic_3d_nscs.py` 的 Part B 从 25-iter on-policy PPO 升级为 **Off-Policy SAC（UTD=10–20 + 回放池, 50k–100k 步）**，并在全轨迹谱上校准**各向异性比联合门控**，在真实 3D `NutAssemblySquare` 外参偏移上打出 `NSCS-RL` vs `DSRL` vs `ResiP` 的完整学习曲线！
