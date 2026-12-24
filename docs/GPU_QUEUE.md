# 统一用卡任务队列（gpu_queue.py）

钱磊 2026-12-18：检索到的 idea 和推进中的实验，凡要用卡的都算任务，按需排队；仓库管理（总监控）能管理队列，保证每张卡一直有活又不挤爆。

脚本：`scripts/offline_queue/gpu_queue.py`，部署副本在 `C:\Users\33539\Desktop\auto\offline-queue\gpu_queue.py`。队列文件 `offline-queue\gpu_tasks.json`（锁 `gpu_tasks.lock`），分发器心跳 `gpu_dispatcher.json`，每个任务的日志在 `gpu_task_logs\<任务号>.log`。

## 谁用什么

| 角色 | 命令 |
|---|---|
| 方向调研子对话 | `submit` 入队 → 后台挂 `wait --id` 零 token 等结果 → 收果后按门禁继续 |
| 仓库管理 | 确认分发器计划任务在跑（巡检 `--full-patrol` 第 [8] 段）；`list` / `prio` / `cancel` / `move` / `retry` / `reconcile` 管队列 |
| 其他角色 | 只读 `list`，不改队列 |

除 `list`、`status`、`wait` 外，其余命令都要在设了 `AUTO_RESEARCH_MODE=explore` 的子进程里运行。

## 入队（方向调研子对话）

一个任务就是一次 `run_remote_experiment.py` 调用，参数原样放在 `--` 之后，**不带 `--node`**（卡由分发器选）：

```powershell
$env:AUTO_RESEARCH_MODE='explore'
python -X utf8 C:\Users\33539\Desktop\auto\offline-queue\gpu_queue.py submit --lane NV3 --cid <本对话ID> --topic NV3-12 --stage probe --priority 40 --est-gpuh 0.5 -- `
  --dir experiments/nv3_12_xxx --script experiments/nv3_12_xxx/run_stage0.py --task nv3_12_stage0a `
  --remote-json stage0a.json --script-args "--seeds 0,1,2 --out {out}" --vram-mib 8000
```

- 入队时自动跑一次 `run_remote_experiment --dry-run`（同一套 strict 预检，不连网），预检不过直接拒收，免得排到了才失败。
- 同一个 `--task` 在队里只能有一个；参数完全相同重复提交返回 `GPUQ_ALREADY_QUEUED`，不会重复派单。
- 优先级数字越小越先：Tier-2 确认建议 30，Stage-0 探针 40，其余 50。仓库管理可以随时调整。
- **G12**：同一个对比的全部臂放在同一个脚本里跑，作为一个任务；确实要拆成多个任务时，后面的任务加 `--same-node-as <前一个任务号>`。
- **阶段与正式版本计数（P1-02）**：支持 `--stage probe|tier1|confirm`、`--plan-version v1`、`--suite <套件>`、`--substage 0a|0b|tier1|confirm`、`--timing`（计时任务强制独占，严禁合跑）。Stage-0 正式方案上限（默认 4 版）按 `(topic, plan_version)` 计数：同版拆套件/0a+0b、Tier-1 与基建 `retry` 不扣新版本；已核实终态的取消/失败单可用 `reconcile --id <TID>` 清 `reconcile_needed` 而不重新排队。
- **持久化防漏醒等待（P0-03）**：推荐 `python -X utf8 Q\gpu_queue.py wait --lane <线名>`（基于 `lane_cursors.json` 按 `task_id#attempt` 持久化未消费终态，彻底消除两次等待/换窗/处理来信之间漏醒；支持 `--manual-ack` + `ack-lane` 崩溃安全消费；信箱异常单报并退避，不静默视为空）。
- **真实环境能力与隔离表（P0-02）**：能力记录含节点、解释器、环境版本、实测时间与 `isolated_packages`（见 `node_capabilities.json`；如 `4090-A` 当前隔离 `mujoco/metaworld`，复测通过才恢复）。自动、指定、同卡、重试、改派统一走同一前置过滤，未知能力不接带 `--needs` 的任务，远端兜底遍历全部候选，登记前置防无记录启动。
- **跳板与远端分层诊断（P1-07）**：L40S 跳板（`4090-A/D/C`）标注最后验证时间、缓存年龄与失败原因，全跳板失联标 `UNKNOWN` 告警，不写成空闲且不自动重派已有远端 ID 的在途任务；Colab 须同时满足 CDP 在线与运行时就绪，boden 须区分通道通与执行端接单。

## 分发器怎么选卡

分发器由 Windows 计划任务 `AutoResearch-GPUQ-Dispatcher` 每分钟跑一轮（`offline-queue\gpuq_tick.pyw` → `gpu_queue.py dispatch`，输出在 `gpu_dispatcher.log`）。之所以不用对话里的守护进程，是因为 Antigravity 服务一重启就会清掉对话的后台任务，计划任务不受影响。每轮零 token，约 3 秒：

1. **自愈**：runner 掉线（进程没了、心跳超过 10 分钟没更新）时，结果已落盘就记完成，否则自动重新入队；远端还占着预约（`.pending`）就派回原节点续收同一次尝试，不会重复起作业。超过 3 次记失败并在巡检报警。
2. **按优先级放卡**，一题放不下不挡后面的题。auto 的顺序（可在 `offline-queue\gpu_queue_config.json` 改 `order`）：
   `l40s-1`（其队列 pending=0 时）→ 空闲的实验室 4090（A/C/D/B/E/5090-A）→ 远端兜底（本机 Colab → boden-4090d 不超过 3 张 → 平台 Colab）。（原 AutoDL 卡已于 2026-12-20 全部停用删除。）
   「空闲」按本地 GPU 管理台 `:8765` 判断：GPU0 没有登记任务（a2r 等别人的任务只要登记了就不会被占），利用率 ≤15%，显存占用 ≤2.5 GiB，剩余显存够这个任务。要给 a2r 留卡，从 `order` 里删掉对应节点即可。
3. 每个任务起一个独立 runner 进程，执行一次 `run_remote_experiment.py --node <选中的卡>`。上传、预检、GPU 管理台登记、等待、收果都照旧由它完成。runner 不依赖分发器存活。

`dispatch --dry-run` 只打印「会把哪个任务派到哪张卡」，不实际派。

### 分发器部署

```powershell
$py = (Get-Command pythonw).Source   # 本机为 E:\miniconda3\pythonw.exe
$act = New-ScheduledTaskAction -Execute $py -Argument '"C:\Users\33539\Desktop\auto\offline-queue\gpuq_tick.pyw"' -WorkingDirectory 'C:\Users\33539\Desktop\auto\offline-queue'
$trg = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 1)
$set = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 10) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -Hidden
# 办公机是笔记本：默认设置在电池供电时不触发（12-18 实测踩坑），必须放开电池条件
Register-ScheduledTask -TaskName AutoResearch-GPUQ-Dispatcher -Action $act -Trigger $trg -Settings $set -Force
```

停用用 `Disable-ScheduledTask AutoResearch-GPUQ-Dispatcher`。临时也可以在对话里用 `dispatch --loop` 当守护进程跑（两者同时跑也安全，`gpu_dispatcher.lock` 保证同一时刻只有一轮）。

## 仓库管理的队列管理

| 操作 | 命令 | 说明 |
|---|---|---|
| 看队列 | `list`（`--all` 含历史，`--json`） | 第一行是摘要，后面每行一个任务：状态、优先级、线/题号、所在卡、已等多久 |
| 调序 | `prio --id T0012 --priority 20` | 立即生效，下一轮按新顺序放卡 |
| 改派 | `move --id T0012 --node 4090-D` | 只改 pending 的任务；已有远端预约的只能回原节点 |
| 取消 | `cancel --id T0012 --why "..."` | pending 直接取消；running 会停掉本地 runner，并尽量停远端（SSH 节点 kill 远端 PID，boden/平台 Colab 发 cancel，L40S 提示人工）。**取消是请求不是停机回执**：改派前先核实远端确实停了，改派用新的 `--local-json` 重新入队 |
| 重试 | `retry --id T0012` | 只对 failed/cancelled |

巡检 `wait_job_done.py --full-patrol` 第 [8] 段（compact 模式最后一行）是 `GPUQ | pending=… running=… failed6h=… | dispatcher=up/DOWN | idle_ssh=…`。告警：

- `GPUQ_DISPATCHER_DOWN`：有待派任务，但分发器心跳超过 5 分钟。先查计划任务 `Get-ScheduledTaskInfo AutoResearch-GPUQ-Dispatcher` 和 `gpu_dispatcher.log`，必要时在对话里临时跑 `dispatch --loop`。
- `GPUQ_TASK_OVERDUE`：在跑时间超过 `--max-wait` 一小时以上。
- `GPUQ_TASK_STARVING`：排队超过 6 小时，看是不是指定的卡一直不空，考虑 `move`。
- `GPUQ_TASK_FAILED`：6 小时内的失败，通知对应线看日志。

## 不变的规矩

- 直接调用 `run_remote_experiment.py`（不经队列）仍然可用，作为兜底，但会绕开排队和改派，**方向调研子对话默认一律走队列**。
- L40S 自己的远端队列、boden/平台 Colab 的执行端不变；分发器只是决定往哪儿派。
- FP32、同卡、`client.py` 登记、禁派节点等规矩不变，由 `run_remote_experiment.py` 保证。
- **长评测按臂原子断点建议**：预计墙钟超过 30 分钟的多模型/多臂评测脚本，推荐按模型或按臂原子落盘 `ckpt_<arm>.json`（先写临时文件再 `os.replace`），重跑或续收时自动跳过已完成臂秒续，与单进程训练存档互补。
