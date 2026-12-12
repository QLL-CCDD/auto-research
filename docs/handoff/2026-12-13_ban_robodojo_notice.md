# 全仓跨对话强制通告：后续所有任务全面禁用 RoboDojo 基准

- **生效时间**：`2026-12-13 02:47 CST`
- **发布方**：总控协调者（`55bbb9d7-f12d-4458-a209-58e7e912deb6`）受用户明确指令发布
- **适用范围**：`QLL-CCDD/auto-research` 仓库下**全部活跃与新建的调研、代码、实验、审计、看板对话**（包括但不限于 `55bbb9d7`、`97fcb750`、`490aa131`、`69d30667`、`ce9e3987`、`30a49362` 及后续任意新开对话）

---

## 一、核心规则（Gate-0 一票否决红线）

1. **新任务全面禁用 `RoboDojo`**：
   - 自本通告生效起，**所有新建、待立项、待上卡、扩表或补充消融的具身/VLA 实验严禁再选择或刷 `RoboDojo` 基准**（该基准质量、区辨度与顶会审稿认可度不足）。
   - SAC 法医审计（`97fcb750`）与队列治理巡检（`490aa131`）已将该条款纳入 **Gate-0 代码与排班否决红线**：凡提交至 `/workspace/auto_queue` 或送审的新实验若包含 `RoboDojo` 评测/训练，直接打回不予排卡。
2. **历史已验证结果保留原样**：
   - 本通告生效前已完成实验、已验证数字或已封存归档的历史结果（含只读封版保护区与已结题证伪归档）**保持原样不动**，无需为删掉历史记录而推翻重跑或修改只读封版文件。

---

## 二、推荐替代公开 3D 强基准清单

请所有后续新课题与扩表任务直接选用顶会（ICML / NeurIPS / CoRL / RSS / ICLR）高度认可的公开标准 3D 基准（且遵守 `PLAYBOOK.md §11` 门禁 2：首小时零特权直测 + 纳入 `≥3B` 强基座）：

| 场景类型 | 推荐公开强基准 | 说明 |
|---|---|---|
| 多任务操控 / 在线 RL / 跨任务泛化 | **`MetaWorld-MT50` / `ML45`**、**`ManiSkill3`** | 物理刚体接触清晰、跨任务覆盖广、公开多基座权重丰富 |
| 语言条件长程操作 / 视觉-语言反事实 | **`LIBERO`（Spatial / Object / Goal / 10）**、**`LIBERO-CF`**、**`CALVIN`** | 标准 VLA 主流评测套，可直接对比官方开源 3B+ 权重 |
| 双臂 / 高自由度 / 精细接触操控 | **`RoboTwin`**、**`RoboMimic`（Can / Square / Transport 等）**、**`RLBench`** | 适合高维动作流、接触动力学与精细操作机制验证 |
| 真实感 Sim2Real / 跨视角与奖励评测 | **`SimplerEnv`**、**`ManiRewardBench`** | 适合视觉偏移、Sim2Real 迁移与零样本奖励/评估研究 |

---

## 三、全仓同步与对话签收状态（2026-12-13）

- **文档规则同步**：已同步更新 [`README.md`](../../README.md)、[`docs/PLAYBOOK.md`](../PLAYBOOK.md)（门禁 2 & §13.4）、[`docs/MASTER_IDEA_LEDGER.md`](../MASTER_IDEA_LEDGER.md)、[`docs/FOUR_TRACKS_DASHBOARD.md`](../FOUR_TRACKS_DASHBOARD.md)、[`docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md`](../IDEA_TAXONOMY_AND_AUDIT_INDEX.md)。
- **跨对话点对点广播**：
  - `97fcb750`（SAC 法医审计）：已通知写入 Gate-0 审码红线；
  - `490aa131`（仓库治理 & 看板巡检）：已通知并已同步更新 `PLAYBOOK.md` / `FOUR_TRACKS_DASHBOARD.md` / `IDEA_TAXONOMY_AND_AUDIT_INDEX.md`（`b2513ae`）；
  - `ce9e3987`（`W2-08 TIME-ARROW`）：已确认当前 `W2-08` **0% 使用 RoboDojo**（仅用 `LIBERO + RoboMimic Can`，后续扩表规划 `MetaWorld / ManiRewardBench / SimplerEnv`）；
  - `69d30667`（`W2-09` 孵化中）：已通知立项直接避开 `RoboDojo`。
- **在训主力核查**：`W2-07 (RL-ANATOMY)` 当前正在 `l40s-1` 训练的 `P95 (P92B v3)` 使用 `MetaWorld-MT50 / ML45`（0% RoboDojo），全线合规，继续全速推进。
