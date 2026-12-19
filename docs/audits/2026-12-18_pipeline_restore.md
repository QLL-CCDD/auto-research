# 2026-12-18 管线停摆诊断与现场恢复

## 现象（12-18 02:20 实测）

- Codex 上的搜索线全部停了：D03、F 在 12-17 20:20 被手动暂停；D01/D02/D04/D06 写 `status.json` 时 `os.replace` 报 `PermissionError [WinError 5]`，被自动暂停；B 处于 `REBIND_REQUIRED`；D05 空闲。各线 6–27 小时没有动静。
- 两个 Codex 审稿服务在 12-17 20:20 被手动暂停。总监控最后一次巡检在 12-17 15:49，发给 monitor 的信 9 小时没人读。
- L40S、两张 5090、4090-A 全部空闲；GPU 管理台还挂着两条 12-16 的残留登记。
- 旧五窗口编排窗 ORCH（d56549bf）没有真正退役：战线表里仍是 active，子代理全部因 429 失败，claim 停在 DISPATCHED。

## 根因

1. **巡检报假绿**：AGENTS.md 指定的巡检脚本是 `offline-queue\wait_job_done.py`，它还是 12-16 22:04 的旧版。另外 3 个派单脚本也和 main 不一致，`ar_mail.py` 没有部署。旧版只输出三行 `PATROL_COMPACT_OK`，既看不到 Codex 线和审稿服务，也看不到信箱。
2. **两张 5090 和实验室 4090 在结构上闲置**：12-16 合入 #20 后，`--node auto` 只在 L40S、本机 Colab、boden、平台 Colab 之间选；而各线简报又规定只用 auto。
3. **没有统一的用卡任务队列**，总监控既不能调序，也看不到全貌（ARCHITECTURE.md 原文写着「调序：未实现」）。
4. **一处卡住整线停**：回执少一个字段就冻结在 `NEEDS_RECONCILE`，文件锁报错也会让整条线进入 PAUSE，没有自动兜底。
5. **层数太多**：全部搬到 Codex 后，宿主、owner、rehome、订单对账、跨运行时信箱、Git 桥层层叠加，任何一层不同步都会静默停摆。

## 恢复动作（本次）

- 部署：`offline-queue\*.py` 同步到 main 7708c73（含 `ar_mail.py`），备份在 `offline-queue\backup-20261218-pre-restore\`。
- 退役：ORCH 和 8 条 Codex 线退出战线表；10 个 `AutoResearch-GPT-*` 计划任务改为 Disable；`watch\*\RETIRED` 已标记。
- 清理：GPU 管理台两条残留登记已结单。
- 交接：存量题清单见 `offline-queue\handover-2026-12-18.md`。

## 结构修复（local/gpu-task-queue）

- 新增 `scripts/offline_queue/gpu_queue.py`，用法见 [GPU_QUEUE.md](../GPU_QUEUE.md)：
  - 入队时先跑预检，同一 `--task` 去重。
  - 分发器零 token，L40S、空闲 4090/5090、远端兜底一起用。
  - 仓库管理可以调序、取消、改派、重试。
  - runner 掉线或远端仍在跑时自动续收，不冻结、不重复起作业。
  - 状态文件用无 BOM 原子写，`os.replace` 失败会重试。
- `wait_job_done.py --full-patrol` 新增第 [8] 段 GPUQ 和对应告警；带 `RETIRED` 标记的 Codex 目录不再计入告警。
- ARCHITECTURE.md 改回五角色现行部署；`docs/prompts/roles/` 提供五类对话的启动提示词。
