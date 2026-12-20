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

## 换窗（P1-06 / P2-02，上下文长度全自动自接续与交接完善标准）

- **统一水位与安全交接点**：Antigravity 对话优先按真实上下文 token（`input_tokens + cache_read_tokens`）计数，**`550K` 软预警 / `750K` 硬预警**（仅当 `transcript.jsonl` 无 token 元数据时按 **`1000 KB`** 兜底；废除旧 `600 KB` 口径）；Codex 窗按实际上下文占比 `60%`。巡检会报 `HUB_ROTATION_RECOMMENDED`。不在任务执行半途强切，等当前原子动作落盘后进入安全交接点。
- **全角色长度换窗自动自接续授权（钱磊 2026-12-20 明确授权）**：凡因**上下文长度触线**引起的换窗，**所有角色（方向线 `NV*`、分总管 `im-*`/`idea-manager`、初审 `auditor`、总控 `controller`、仓库管理 `monitor`、管线升级 `upgrade`）一律在安全交接点由本窗直接调用本机 `ConversationService/CreateConversation` 自动拉起下一代新窗无缝接棒**，无需停单等钱磊拍板或发信干等总管代开。“禁自指”仅指禁止向自己发 `ar_mail` 申请换窗；仅当某窗口**异常掉线/卡死无法自救**时，才由对应分总管、仓库管理或钱磊代开替换窗。
- **交接完善七步硬检查清单（缺一不可，防丢状态、防双写、防漏监听）**：
  1. **安全节点停新落盘**：完成当前原子动作（写文件/入队/结单/发回执；**总控必须先把已 PASS 票的 `checks.json` 写完再交权**），停止接新单。
  2. **全量状态对账**：核对 `ar_mail.py inbox --to <自己>` 未读信、`gpu_queue.py list` 在途作业、`gpt_bridge_host.py status` 在途委托及 `review_queue` 未决审稿票。
  3. **完整交接单落盘**：写 `Q\handover-<角色或线名>-<YYYY-MM-DD>.md`（推荐 ≤4 KB，**8 项必填不得留白**）：
     - ① 旧窗 CID、角色专属 ID 文件 / 战线名 / 号段 / owner 及精确接管命令（`--replace <旧CID>` 或无 BOM 覆写 ID 文件）；
     - ② 专属笔记路径与持久 Codex 顾问 `thread_id`（如有，明确要求继续 `resume` 复用、严禁新建线程）；
     - ③ 活跃任务键与各分支现状；
     - ④ 当前证据版本哈希与关键文件路径；
     - ⑤ 未读信件与未决票据清单；
     - ⑥ 在途 GPU / GPT 作业表（含 `Txxxx`、节点、`.pending` 路径）；
     - ⑦ 新窗首轮必须执行的接管命令与前 3 步动作；
     - ⑧ 永久禁止重做 / 已止损避坑清单。
  4. **清零旧窗后台监听**：执行 `manage_task(list)` 并结束旧窗自己的 `ar_mail wait` / `gpu_queue wait` / `--wait-reviews` / `schedule`（**切勿**杀远端 GPU 作业），彻底杜绝旧新双窗同时消费信箱或游标。
  5. **自动拉起新窗（携带完整上下文与首轮验收动作）**：用本机 `ConversationService/CreateConversation` 拉起下一代窗（模型默认 `gemini-4-neon-high` 或取 `Q\role_models.json`，带上 `projectId` 保证左栏可见）：
     ```powershell
     $h=@{'Content-Type'='application/json';'Connect-Protocol-Version'='1';'x-antigravity-csrf-token'=$env:ANTIGRAVITY_CSRF_TOKEN}
     $prompt = @"
     你现在担任 <角色名与线名/地址>（vN 接班窗），无缝接班因上下文触线交权的旧窗 `<旧CID>`。
     首轮必须按顺序完成以下 4 步，全部落盘后再继续推进业务：
     1. 必读规范与交接单：`Q\role_prompts\00_common.md`、`<对应角色入口提示词>`、`Q\handover-<角色或线名>-<YYYY-MM-DD>.md`（以及专属笔记/原方向设定文件，如有）；
     2. 原子接管绑定：执行交接单中的 `--enroll-lane ... --replace <旧CID>` 或 `--bind-role ... --replace <旧CID>` 或无 BOM 覆写专属 `*_id.txt`（分总管须同步更新 `Q\idea_manager_codex_threads.json` 的 `manager_cid`）；
     3. 立即重挂本角色唯一后台等待（`gpu_queue.py wait` / `ar_mail.py wait` / `--wait-reviews` / 仓库管理唯一 30m `schedule`）；
     4. 简短回读确认 6 项核心交接状态（含未读信、在途作业、持久 Codex `thread_id` 与禁止重做项）后立刻接续推进下一步动作。
     "@
     $b=@{title="<清晰标题，如 方向·NV104(v2) ...>"; model="gemini-4-neon-high"; prompt=@(@{text=$prompt})}
     if($env:ANTIGRAVITY_PROJECT_ID){ $b.projectId=$env:ANTIGRAVITY_PROJECT_ID }
     Invoke-RestMethod -Method Post -Uri "http://$env:ANTIGRAVITY_LS_ADDRESS/product.v1.ConversationService/CreateConversation" -Headers $h -Body ([Text.Encoding]::UTF8.GetBytes(($b|ConvertTo-Json -Depth 5)))
     ```
  6. **落地验活与备案**：确认 API 返回有效新 `conversation_id` 后，在本旧窗输出 `ROTATED_TO=<新CID>` 与交接单路径；方向线顺手向所属分总管（`--to <im-*>`）发一封极简交接备案信（含新旧 CID 与交接单路径，免回复）。
  7. **旧窗彻底封存**：旧窗交权后绝不再接新单或改写任何 ID 文件/台账/队列；若新窗 2 分钟内未完成接管，巡检 `NUDGE_REQUIRED` / `HUB_ROTATION_RECOMMENDED` 自动兜底告警。
