# 五类运行职责 + 一项工程维护启动提示词（P2-01 唯一入口表）

| 分类 | 文件 | 角色 | 数量 | 唯一写入者（关键状态） | 谁开 / 接替方 |
|---|---|---|---|---|---|
| 工程维护 | [01_pipeline_upgrade.md](01_pipeline_upgrade.md) | 管线升级 | 1 | `pipeline_optimizer_id.txt`、受控部署 | 长度换窗：本窗自主自接续；掉线：钱磊 |
| 运行职责 1 | [02_idea_manager.md](02_idea_manager.md) | idea 总管 | 每专项 1 个 | `idea_manager_*_id.txt`、`lane_prompts/` | 长度换窗：本窗自主自接续；掉线：钱磊 |
| 运行职责 2 | [03_direction_lane.md](03_direction_lane.md) | 方向调研子对话（模板） | 每大方向 1 个 | 本线实验目录与回执 | 长度换窗：本窗自主自接续；首开/掉线：分总管 |
| 运行职责 3 | [04_review_auditor.md](04_review_auditor.md) | 审查窗口·初审 | 1 | `early_auditor_id.txt`、初审结单 | 长度换窗：本窗自主自接续；掉线：钱磊/总管 |
| 运行职责 4 | [05_review_controller.md](05_review_controller.md) | 审查窗口·总控 | 1 | `lead_controller_id.txt`、`checks.json` | 长度换窗：本窗自主自接续；掉线：钱磊/总管 |
| 运行职责 5 | [06_repo_manager.md](06_repo_manager.md) | 仓库管理（总监控） | 1 | `repo_manager_id.txt`、唯一 30m `schedule` | 长度换窗：本窗自主自接续；掉线：钱磊/总管 |

共同约定见 [00_common.md](00_common.md)，调研与筛选总原则见 [IDEA_RESEARCH_PRINCIPLES.md](IDEA_RESEARCH_PRINCIPLES.md)，实验与门禁规范见 [RESEARCH_NORMS.md](RESEARCH_NORMS.md)，每个提示词都会让新对话先读它们。

开窗顺序：仓库管理 → 两个审查窗口 → idea 总管 → idea 总管再开各方向子对话。管线升级随时都可以开。

数据流：

```mermaid
flowchart LR
  IM["idea 总管"] -->|"开窗 + 方向/去重边界"| L["方向调研子对话 ×N"]
  L -->|"submit 用卡任务"| Q["gpu_queue 任务队列"]
  Q -->|"分发器每分钟放卡"| GPU["L40S / 4090 / 5090 / Colab / boden"]
  GPU -->|"wait 唤醒"| L
  L -->|"--enqueue-review auditor"| A["审查窗口·初审"]
  A -->|"ar_mail 裁决"| L
  L -->|"--enqueue-review controller"| C["审查窗口·总控"]
  C -->|"ar_mail 裁决 + checks.json"| L
  L -->|"ar_mail 每张卡的摘要"| IM
  M["仓库管理"] -->|"30m 巡检 / prio cancel move retry"| Q
  M -->|"ar_mail 催线 / 换窗提醒"| L
```
