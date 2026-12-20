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

- 地址：角色 `idea-manager`（单总管模式）、各已登记分总管独立地址（`Q\idea_manager_im_<slug>_id.txt` → `im-<slug>` 如 `im-iclr`/`im-jepa`/`im-a2rsim`，或 `Q\idea_manager_<编号>_id.txt` → `idea-manager-<编号>`）、`monitor`（仓库管理）、`auditor`（初审）、`controller`（总控）、`upgrade`（管线升级）、`gpt`（GPT 委托）、`remote`（still.fail 主对话），以及各方向子对话在 `nv_lanes.json` 里登记的线名。写错或已退役的地址会直接报错；`ar_mail` 按 `--to` 直接投递对应信箱（不会自动改投），多总管模式下方向线必须直接发给自己的分总管地址（如 `--to im-iclr`）。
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

- **统一水位与安全交接点**：Antigravity 对话优先按真实上下文 token（`input_tokens + cache_read_tokens`）计数，**`550K` 软预警 / `750K` 硬预警**（仅当 `transcript.jsonl` 无 token 元数据时按 **`1000 KB`** 兜底；废除旧 `600 KB` 口径）；Codex 窗按实际上下文占比 `60%`（Codex 侧换窗走原生新线程或 `ar_watch.py rehome`，不套用下方 Antigravity API）。巡检会报 `HUB_ROTATION_RECOMMENDED`。不在任务执行半途强切，等当前原子动作落盘后进入安全交接点。
- **全角色长度换窗自动自接续授权（钱磊 2026-12-20 明确授权）**：凡因**上下文长度触线**引起的换窗，**所有 Antigravity 角色（方向线 `NV*`、分总管 `im-*`/`idea-manager`、初审 `auditor`、总控 `controller`、仓库管理 `monitor`、管线升级 `upgrade`）一律在安全交接点由本窗直接调用本机 `ConversationService/CreateConversation` 自动拉起下一代新窗无缝接棒**，无需停单等钱磊拍板或发信干等总管代开。“禁自指”仅指禁止向自己发 `ar_mail` 申请换窗；仅当某窗口**异常掉线/卡死无法自救**时，才由对应分总管、仓库管理或钱磊代开替换窗。
- **交接完善七步硬检查清单（顺序不可颠倒，防漏消费、防双写、防丢状态）**：
  1. **安全节点停新落盘**：完成当前原子动作（写文件/入队/结单/发回执；**总控必须先把已 PASS 票的 `checks.json` 与 `--resolve-review --notify` 全部写完再交权**），停止接新单。
  2. **先清零旧窗后台监听（防终态漏消费与双写）**：执行 `manage_task(list)` 并结束旧窗自身的全部监听（`gpu_queue wait`、`ar_mail wait`、`--wait-reviews`、`schedule`；**切勿杀远端 GPU 作业**）。方向线日常应使用 `gpu_queue.py wait --lane <线名> --manual-ack` 并在实际处理完终态后再调 `ack-lane` 确认；**必须先停监听再对账**，同时检查停监听前已返回但尚未处理的等待输出，彻底杜绝自动 ACK 漏消费窗口。
  3. **停监听后执行最终全量状态对账**：核对 `ar_mail.py inbox --to <自己>` 完整未读信、`gpu_queue.py list --all` 全量作业（不限于默认 6 小时窗口）、方向线补跑一次 `gpu_queue.py wait --lane <线名> --manual-ack --timeout 1`（基于 `lane_cursors.json` 的 `unconsumed_for_lane` 检查未确认终态键且不消费游标；注意有未确认终态时会提前返回，未读信完整清单始终以 `ar_mail.py inbox --to <自己>` 为准）、`gpt_bridge_host.py status` 在途委托及 `wait_job_done.py --list-reviews` 未决审稿票。
  4. **写齐 8 项完整交接单（每次尝试必须生成全新唯一文件名）**：写入 `Q\handover-<角色或线名>-<YYYY-MM-DD>-<旧CID前8位>-<8位随机hex>.md`（推荐 ≤4 KB，例如用 `[guid]::NewGuid().ToString('N').Substring(0,8)` 生成 8 位随机 hex；**每次新换窗尝试包括同日重试都必须生成全新唯一文件名，严禁复用已撤销或历史文件名**，防止已撤销的迟到新窗借重试同名文件复活绑定；文件名必须以 `handover-` 开头、`.md` 结尾；**8 项必填不得留白**）：
     - ① 旧窗 CID、角色专属 ID 文件 / 战线名 / 号段 / owner 及精确接管命令（**全部 6 类非方向线角色 `auditor`/`controller`/`monitor`/`upgrade`/`idea-manager`/`im-<slug>`/`idea-manager-<tag>` 统一走 `--bind-role <角色> --cid $env:ANTIGRAVITY_CONVERSATION_ID --replace <旧CID> --handover-file <本次唯一交接单绝对路径>`**；方向线统一走 `--enroll-lane <线名> --cid $env:ANTIGRAVITY_CONVERSATION_ID --replace <旧CID> --handover-file <本次唯一交接单绝对路径> [--owner <所属总管>]`，均在绑定锁内原子校验交接单有效，禁止手工无锁覆写 `*_id.txt`）；
     - ② 专属笔记路径、原方向设定文件路径（如 `Q\lane_prompts\<线名>.md`）与持久 Codex 顾问 `thread_id`（如有，明确要求继续 `resume` 复用、严禁新建线程；分总管绑定成功后同步更新 `Q\idea_manager_codex_threads.json` 的 `manager_cid`）；
     - ③ 活跃任务键与各分支现状；
     - ④ 当前证据版本哈希与关键文件路径；
     - ⑤ 未读信件与未决票据清单；
     - ⑥ 在途 GPU / GPT 作业表（含 `Txxxx`、节点、`.pending` 路径、未 `ack-lane` 键及已返回但待处理结果）；
     - ⑦ 新窗首轮必须执行的接管命令、必挂监听集合与前 3 步动作（各角色监听集合：方向线=`gpu_queue wait --manual-ack` 或 `ar_mail wait`；分总管/管线升级=`ar_mail wait`；初审/总控=`--wait-reviews` + `ar_mail wait`；仓库管理=唯一 30m `schedule` + `ar_mail wait`；**必须绑定返回码 0 后才挂起监听**）；
     - ⑧ 永久禁止重做 / 已止损避坑清单。
  5. **自动拉起新窗（使用单引号顶格 here-string 防 PowerShell 转义坑）**：调用本机 `ConversationService/CreateConversation`（模型默认 `gemini-4-neon-high` 或取 `Q\role_models.json`，带上 `projectId` 保证左栏可见；把 `<...>` 替换为真实值后执行，注意 `@'` 与 `'@` 必须顶格无前导空格）：
```powershell
$h = @{'Content-Type'='application/json';'Connect-Protocol-Version'='1';'x-antigravity-csrf-token'=$env:ANTIGRAVITY_CSRF_TOKEN}
$prompt = @'
你现在担任 <角色名与线名/地址>（vN 接班窗），无缝接班因上下文触线交权的旧窗 <旧CID>。
首轮必须按顺序完成以下 4 步，全部落盘后再继续推进业务：
1. 必读规范与交接单：C:\Users\33539\Desktop\auto\offline-queue\role_prompts\00_common.md、<对应角色入口提示词>、<本次唯一 8 项交接单绝对路径>（以及专属笔记/原方向设定文件，如有）；若该交接单文件不存在或已被改为 .aborted，说明本次换窗已中止，立即停单退出且严禁执行绑定；
2. 同锁条件接管绑定：执行交接单第 1 项带 --replace <旧CID> --handover-file <本次唯一 8 项交接单绝对路径> 的 --bind-role 或 --enroll-lane 命令（若返回码 5/HANDOVER_ABORTED 说明旧窗已撤销本次换窗，立即退出严禁挂监听；分总管在 --bind-role 成功后同步更新 offline-queue\idea_manager_codex_threads.json 的 manager_cid）；
3. 绑定确认成功（exit 0）后再挂起交接单第 7 项规定的本角色全部后台监听（严禁跳过绑定直接抢挂监听）；
4. 逐项回读确认交接单全部 8 项状态（含未读信、在途作业、持久 Codex thread_id 与禁止重做项）后立刻接续推进下一步动作。
'@
$b = @{title='<清晰标题，如 方向·NV104(v2) ...>'; model='gemini-4-neon-high'; prompt=@(@{text=$prompt})}
if ($env:ANTIGRAVITY_PROJECT_ID) { $b.projectId = $env:ANTIGRAVITY_PROJECT_ID }
Invoke-RestMethod -Method Post -Uri "http://$env:ANTIGRAVITY_LS_ADDRESS/product.v1.ConversationService/CreateConversation" -Headers $h -Body ([Text.Encoding]::UTF8.GetBytes(($b | ConvertTo-Json -Depth 5)))
```
  6. **确认接管成功后再封存（任何创建失败/不确定/超时一律先同锁撤销，防迟到双写）**：
     - 若 `CreateConversation` 调用报错、超时或未收到 `<新CID>`（创建结果不确定，服务端可能已创建出新窗），**严禁直接重试或恢复监听**：必须先在同一把绑定锁内执行 `--abort-handover <本次唯一交接单路径> --cid <旧CID> --role <角色>|--lane <线名>`；若返回 `5`/`HANDOVER_ALREADY_TAKEN_OVER` 说明新窗已抢先接管成功，旧窗立即封存；仅当返回 `0` 确认本次交接单已撤销为 `.aborted` 后，才可恢复旧窗自身全部后台监听（含仓库管理 30m `schedule`），或生成**全新 8 位随机 hex**交接单至多重试 1 次（再次失败或超时同样先 `--abort-handover` 确认返回 `0` 再恢复监听并汇报钱磊或所属总管）；
     - 创建返回 `<新CID>` 后，等待约 45–90 秒核验 `Q\nv_lanes.json` 或对应 `Q\*_id.txt` 是否已切换为 `<新CID>`：**确认已切换为 `<新CID>` 后**再输出 `ROTATED_TO=<新CID>` + 交接单路径进入封存，方向线向实际所属总管（`--to <所属总管地址>`，兼容 `im-*` / `idea-manager-<编号>` / `idea-manager`）发极简备案信（免回复）；
     - 若 90 秒后仍指向 `<旧CID>`，先检查 `brain\<新CID>\.system_generated\logs\transcript.jsonl`：若新窗仍在正常跑首轮，再等待一次 60 秒复查；若新窗已停滞/报错未接管，**先在同一把绑定锁内原子撤销本次换窗授权**：全部 6 类非方向线角色（含分总管 `im-*`/`idea-manager` 与管线升级 `upgrade`）执行 `wait_job_done.py --abort-handover <本次唯一交接单路径> --cid <旧CID> --role <角色>`，方向线执行 `wait_job_done.py --abort-handover <本次唯一交接单路径> --cid <旧CID> --lane <线名>`（同锁校验仍属 `<旧CID>` 后将交接单重命名为 `.aborted`，使迟到的 `--replace --handover-file` 必然返回 `5` 失败；若返回 `5`/`HANDOVER_ALREADY_TAKEN_OVER` 说明新窗已抢先接管成功，旧窗立即封存）；仅当 `--abort-handover` 返回 `0` 并向 `<新CID>` 发 `send_message` 声明中止后，才恢复旧窗监听并汇报钱磊/所属总管（若后续需要重新发起换窗，必须重新生成新的 8 位随机 hex 交接单文件名，即使误建同名文件亦会被 `.aborted` 墓碑拦截）。同时保留各角色自围栏检查（特别是仓库管理每轮 `schedule` 触发先验 `repo_manager_id.txt == $env:ANTIGRAVITY_CONVERSATION_ID`）作双保险；30 分钟巡检仅作辅助兜底。
  7. **旧窗彻底封存**：仅在第 6 步确认绑定已切换至 `<新CID>` 后，旧窗彻底停单封存，绝不再接新活或改写任何 ID 文件、台账、队列或信箱。
