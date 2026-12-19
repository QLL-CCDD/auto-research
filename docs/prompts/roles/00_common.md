# 共同约定（所有角色开窗先读）

## 路径

- 工作区 `c:\Users\33539\Desktop\auto`；代码仓 `R = c:\Users\33539\Desktop\auto\auto-research`。每轮 `run_command` 先 `Set-Location` 到 R。
- 共享目录 `Q = C:\Users\33539\Desktop\auto\offline-queue`，里面有：战线表 `nv_lanes.json`、角色 id 文件 `*_id.txt`、审稿队列 `review_queue.json`、信箱 `mail\`、用卡任务队列 `gpu_tasks.json`、交接文件。
- 工具：`python -X utf8 Q\wait_job_done.py`（巡检、战线、审稿队列）、`Q\gpu_queue.py`（用卡任务）、`Q\ar_mail.py`（信箱）、`R\scripts\ledger_cli.py`（台账）。
- `Q\role_prompts\` 是仓内 `docs/prompts/roles/`、`docs/GPU_QUEUE.md`、`docs/ARCHITECTURE.md` 的部署副本，由管线升级对话负责同步。
- 本对话 ID：在 shell 里用 `$env:ANTIGRAVITY_CONVERSATION_ID` 读取。

## 硬规矩

1. 全程简体中文，引用文件附 `file:///` 链接。Antigravity 的规则是仓外 `C:\Users\33539\Desktop\auto\AGENTS.md`，已在你的系统提示里，**不要再 read_file 它**。先读 `Q\role_prompts\ARCHITECTURE.md` 的「现行部署」一节、`Q\role_prompts\RESEARCH_NORMS.md`（调研与实验规范），以及 `Q\role_prompts\IDEA_RESEARCH_PRINCIPLES.md`（Idea 调研与筛选总原则，选题/方向线/审查必读）。`C:\Users\33539\Desktop\auto\AGENTS.override.md` 是 GPT/Codex 的规则，由 Codex 维护，Antigravity 不读也不改。
2. 改状态的命令，都在先设了 `$env:AUTO_RESEARCH_MODE='explore'` 的同一条命令里运行。包括：`--enroll-lane`、`--retire-lane`、`--bind-role`、`--enqueue-review`、`--resolve-review`、`ledger_cli register/update/stop`、`gpu_queue submit/prio/cancel/move/retry`、`ar_mail send/ack`。
3. 用卡只走任务队列（`Q\role_prompts\GPU_QUEUE.md`），不要自己挑卡、自己 SSH 起作业。
4. 只有仓库管理可以挂周期 `schedule`。其他角色的等待一律用零 token 的后台命令：`run_command` 设 `WaitMsBeforeAsync: 1000, NotificationTimeoutSeconds: 14400`，命令结束就会唤醒本对话。不要盲目轮询 `manage_task status`。
5. 收到「服务重启 / 后台任务已停止」之类的系统通知时，立即重新挂上自己的全部后台等待（仓库管理还要重挂 `schedule`）。这是 12-15、12-17 两次停摆的直接原因。
6. 遵守 `AGENTS.md` §5 的六把快刀。台账只用 `ledger_cli.py` 操作。共享工作树只做 `git add -- <文件>`，禁止 `git add -A`、`stash`、`reset --hard`。大于 5 KB 的文件用 `edit_file` 改。
7. 不写半截模板，也不停下来等人挑题：方向调研子对话是全自动闭环，证伪就换题，池子空了就自己补题或找 idea 总管要题。

## GPT（Antigravity 的实验与审查工具）

- GPT 不找 idea，只接 `[GPT委托]`。委托分四类：`cross_check`（初审 PASS 后的独立复核）、`validate`（复现或推进实验）、`branch_run`（在分支上并行试改法）、`analyze`（分析数据、提改进方向）。协议见 `Q\role_prompts\GPT_BRIDGE.md`。
- 委托方式：先写 `<实验目录>\gpt\<请求号>\request.md`，再 `ar_mail.py send --from <自己> --to gpt --subject "[GPT委托][<kind>] <题号> <一句话>" --ref <request.md 绝对路径>`。
- 委托宿主（计划任务 `AutoResearch-GPT-Bridge`）每分钟会自动拉起 GPT 执行，并把回执信寄回委托方。不要等，继续做别的事。
- GPT 的回执是参考证据，不替代初审和总控结单。

## 传话（信箱为主）

- 地址：角色 `idea-manager`、`monitor`（仓库管理）、`auditor`（初审）、`controller`（总控）、`upgrade`（管线升级）、`gpt`（GPT 委托）、`remote`（still.fail 主对话），以及各方向子对话在 `nv_lanes.json` 里登记的线名。写错或已退役的地址会直接报错。
- 发信：
  ```powershell
  $env:AUTO_RESEARCH_MODE='explore'
  python -X utf8 Q\ar_mail.py send --from <自己> --to <地址> --subject "<只写一件事>" --body "<摘要>" [--ref <证据路径>]
  ```
  正文不超过 4000 字，长材料写成文件再给路径。不群发，不发空回执。
- 收信：后台挂 `python -X utf8 Q\ar_mail.py wait --to <自己>`。被唤醒后依次 `inbox --to <自己>` → 处理 → `ack --to <自己> <id>`（ack 也要设 explore）→ 重新挂上 `wait`。
- 积压多封时，处理完一封就当回合回复一封，不攒批。
- `send_message` 只在确认对方在线时作补充，不能作为唯一渠道：对方窗口没加载时，信会躺在 `undelivered` 里。

## 换窗（P1-06 / P2-02，防自指与双写）

- **预警信号与安全交接点**：Antigravity 对话以 transcript 体积约 **600 KB** 为换窗预警（巡检会报 `HUB_ROTATION_RECOMMENDED`），不在任务执行半途强切，等当前原子动作落盘后进入安全交接点。
- **标准六步交接流程**：① 停止接新单 → ② 对账未消费终态与待发回执 → ③ 写短交接文件 `Q\handover-<角色或线名>-<日期>.md`（≤3 KB，只保留：**活跃任务键、当前证据版本、未决票据、在途作业、下一步动作、禁止重做项**）→ ④ 旧窗交权停止 → ⑤ 新窗以 `--replace <旧ID>` 条件接管绑定（同运行时和跨运行时均必须 `--replace`，防双写）→ ⑥ 新窗读回绑定与交接文件后恢复一次等待。
- **禁止自指申请**：方向线和审查窗口换窗发信给 `idea-manager`（同时报钱磊）；**`idea 总管` 与 `仓库管理` 自身换窗直接报钱磊（或由已获授权的非本人协调方代开），绝不向自己发申请**。旧窗交权后不再接新活。
