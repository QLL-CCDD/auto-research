# 共同约定（所有角色开窗先读）

## 路径

- 工作区 `c:\Users\33539\Desktop\auto`；代码仓 `R = c:\Users\33539\Desktop\auto\auto-research`。每轮 `run_command` 先 `Set-Location` 到 R。
- 共享目录 `Q = C:\Users\33539\Desktop\auto\offline-queue`，里面有：战线表 `nv_lanes.json`、角色 id 文件 `*_id.txt`、审稿队列 `review_queue.json`、信箱 `mail\`、用卡任务队列 `gpu_tasks.json`、交接文件。
- 工具：`python -X utf8 Q\wait_job_done.py`（巡检、战线、审稿队列）、`Q\gpu_queue.py`（用卡任务）、`Q\ar_mail.py`（信箱）、`R\scripts\ledger_cli.py`（台账）。
- `Q\role_prompts\` 是仓内 `docs/prompts/roles/`、`docs/GPU_QUEUE.md`、`docs/ARCHITECTURE.md` 的部署副本，由管线升级对话负责同步。
- 本对话 ID：在 shell 里用 `$env:ANTIGRAVITY_CONVERSATION_ID` 读取。

## 硬规矩

1. 全程简体中文，引用文件附 `file:///` 链接。Antigravity 规则 `C:\Users\33539\Desktop\auto\AGENTS.md` 已在系统提示里，**严禁 `read_file` 重读**。**省 Token 铁律：严禁开窗整读 `ARCHITECTURE.md`（18 KB）、`RESEARCH_NORMS.md`（10 KB）、`IDEA_RESEARCH_PRINCIPLES.md`（20 KB）或 `GPU_QUEUE.md` 等长文档**——核心规则均已内联在本文件与对应角色提示词中，仅在遇到具体字段/规则疑问时用 `Select-String` 按需查阅对应片段。`C:\Users\33539\Desktop\auto\AGENTS.override.md` 是 GPT/Codex 规则，Antigravity 不读不改。
2. 改状态的命令，都在先设了 `$env:AUTO_RESEARCH_MODE='explore'` 的同一条命令里运行。包括：`--enroll-lane`、`--retire-lane`、`--bind-role`、`--enqueue-review`、`--resolve-review`、`ledger_cli register/update/stop`、`gpu_queue submit/prio/cancel/move/retry`、`ar_mail send/ack`。
3. 用卡只走任务队列（`Q\role_prompts\GPU_QUEUE.md`），不要自己挑卡、自己 SSH 起作业。
4. 只有仓库管理可以挂周期 `schedule`。其他角色的等待一律用零 token 的后台命令：`run_command` 设 `WaitMsBeforeAsync: 1000, NotificationTimeoutSeconds: 14400`，命令结束就会唤醒本对话。不要盲目轮询 `manage_task status`。
5. 收到「服务重启 / 后台任务已停止」之类的系统通知时，立即重新挂上自己的全部后台等待（仓库管理还要重挂 `schedule`）。这是 12-15、12-17 两次停摆的直接原因。
6. 遵守 `AGENTS.md` §5 的六把快刀。台账只用 `ledger_cli.py` 操作。共享工作树只做 `git add -- <文件>`，禁止 `git add -A`、`stash`、`reset --hard`。大于 5 KB 的文件用 `edit_file` 改。
7. 不写半截模板，也不停下来等人挑题：方向调研子对话是全自动闭环，证伪就换题，池子空了就自己补题或找 idea 总管要题。

## GPT / Codex 本地自驱闭环与委托（MOTHER-LOOP-1224 + PLAN-CONTEXT-20261224）

- **新题一次性移交（`G handoff`）**：新题完成原 `register` 和独立复核后（台账核实用 `ledger_cli.py status --id <题号> --json`），方向窗仅执行**一次** `G handoff <题号> --research <原调研包> --due <带时区截止>`。Codex 现网已自动把规划的 `binding`、`research`（含外审原文及已有 `decision`）、`prior_closeout` 整字段传给 Astra High 持久规划母窗（控制器补齐冻结字段，超长按 JSON 键补读，取消只读命令 3 条限制，摘录截断由 Codex 自行查原件）；移交后由 Codex 独占该题实验实施，在原本地 Bridge 内自驱 `Astra High 母窗规划 → Astra High 隔离执行端自修运行 → 独立只读 Astra High 验收 → 授权内续批`，按 Idea、目标现象及论文关键证据决策（无价值实验可收口），普通工程问题由 Astra High 隔离执行端在已签范围内自修补齐，每题原目录落盘 `codex_handoff.json` 与 `codex_result.json`，**批内不再发信**；仅终态经原信箱**单次通知**方向窗。保留停令、独立复核、原预算，**禁止双派**；旧在途课题一律按原键静态接续，不自动迁移。旧提示与本口径不一致处以本次为准。
- **独立点对点 `[GPT委托]`（仅限旧在途或非 handoff 辅助复核）**：GPT 不找 idea，只接 `[GPT委托]`（`cross_check` / `validate` / `branch_run` / `analyze`）。Stage-0a 每题至多 1 次 `analyze`；写完 `<实验目录>\gpt\<请求号>\request.md` 后**必须先跑 `python -X utf8 Q\gpt_bridge_host.py dry-run --request <path>` 通过本地 0-Token 合同预检**，再 `ar_mail.py send --from <自己> --to gpt --subject "[GPT委托][<kind>] <题号> <一句话>" --ref <request.md 绝对路径>`。不要空等，继续做别的事。
- GPT 的回执是参考证据，不替代初审和总控结单。

## 传话（信箱为主）

- 地址：角色 `idea-manager`、各已登记分总管独立地址（`Q\idea_manager_im_<slug>_id.txt` → `im-<slug>` 如 `im-iclr`/`im-jepa`/`im-a2rsim`，或 `Q\idea_manager_<编号或名>_id.txt` → `idea-manager-<编号或名>`）、`monitor`（仓库管理）、`auditor`（初审）、`controller`（总控）、`upgrade`（管线升级）、`gpt`（GPT 委托）、`remote`（still.fail 主对话），以及各方向子对话在 `nv_lanes.json` 里登记的线名。写错或已退役的地址会直接报错；多总管模式下发给 `idea-manager` 的方向线来信会自动按归属路由到对应分总管，但各线应优先直接发给自己的分总管地址。
- 发信：
  ```powershell
  $env:AUTO_RESEARCH_MODE='explore'
  python -X utf8 Q\ar_mail.py send --from <自己> --to <地址> --subject "<只写一件事>" --body "<摘要>" [--ref <证据路径>]
  ```
  正文不超过 4000 字，长材料写成文件再给路径。不群发，不发空回执。
- 收信：后台挂 `python -X utf8 Q\ar_mail.py wait --to <自己>`。被唤醒后依次 `inbox --to <自己>` → 处理 → `ack --to <自己> <id>`（ack 也要设 explore）→ 重新挂上 `wait`。
- 积压多封时，处理完一封就当回合回复一封，不攒批。
- `send_message` 只在确认对方在线时作补充，不能作为唯一渠道：对方窗口没加载时，信会躺在 `undelivered` 里。

## 换窗（2026-12-24 分角色水位 + 无缝自旋接班，永不因上限中断实验）

- **分角色软/硬水位（共享真相源 `Q\context_watermarks.py` + `Q\context_watermarks.json`）**：
  - 高频 `NV*` 方向窗 / 活跃 `im-*` 总管 / 其余默认：**`720K` 软限（`[SOFT]`） / `820K` 硬限（`[HARD]`）**（`SOFT..HARD` 放行当前实验提交并提示自旋换窗，`>=HARD` 仅拦截新增 GPU 提交，查询/等待/收果/交接永不拦截）。
  - 仓库管理（`monitor`）/ 跨方向总控（`controller`）：**`500K / 600K`**；独立冷审查（`auditor`）：**`220K / 300K`**；管线升级（`upgrade`）：**无自动换窗限制（由钱磊手动换）**。
- **防上下文暴涨两条硬规**：
  - 方向主窗**禁止直接批量 `search_web`**，统一交 `research` 子代理汇总回传；
  - 新窗接班**不再重复整读 `00_common.md`**（共同纪律已在 `AGENTS.md`）。
- **`/compact` vs 自动开新窗选型**：
  - **无人值守（方向窗、总管、`monitor`、`controller`、`auditor`）一律自动开新窗口（自旋接班）**，禁止依赖需人工触发的 `/compact`；**`upgrade` 保持人工换窗例外**；
  - 仅在用户人工在场交互调试、希望保留同窗语境时由用户手动输入 `/compact`；独立审查或历史污染一律开新窗。
- **零断档自旋接班闭环（严禁旧窗在候任窗 `READY` 前提前停机）**：
  1. 触达本角色 `SOFT`（或预计下一轮跨越 `HARD`）时，完成当前原子落盘并写 `≤2 KB` 交接单 `Q\handover-<角色或线名>-<日期>.md`：
     - **首部重心（必须保留且置顶）**：**宏观 Idea 与目标顶会定位** + **以中稿为核心的故事主线**（核心科学主张、拟铸概念、正文 2–4 个关键决定性证据的当前进度、还差哪块关键拼图即可收口成文）。
     - **精简状态（只留关键指针）**：在途任务/请求键、当前证据版本、最高杠杆下一步、已证伪禁重做项。
     - **防跑偏红线**：**不要在交接单或后续动作中过分执着于局部细碎调参优化，也不要教条式拘泥于之前调研规范里的繁琐实验理念**；一切服务于“把核心中稿故事讲硬、尽早达标收口或果断止损”。
  2. 直接运行一键幂等接班命令：
     ```powershell
     python -X utf8 C:\Users\33539\Desktop\auto\offline-queue\context_watermarks.py rotate --role <direction|idea_manager|monitor|upgrade> --target <线名或角色名> --handover <交接单路径> --wait-ready 120
     ```
  3. **只有返回 `ROTATE_READY`（已核实新窗完成绑定切换或写入 `READY` 回执）后，旧窗方可停止接新活并退出**；若返回 `ROTATE_PENDING_RECOVERY`，旧窗**严禁提前停机**，须保持最低限度收果/运维并等待守护告警或二次接班。
- **全部活跃角色均已获自旋换窗授权（钱磊 2026-12-24 确认）**：任何角色（含方向窗、专项总管、`monitor`、`upgrade`）均直接走 `context_watermarks.py rotate` 幂等自旋接班，绝不向自己发申请、也绝不干等人工开窗造成实验或运维断档。
