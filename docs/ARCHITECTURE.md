# 对话分工（钱磊 2026-12-16 定，以 15 号晚上的架构为准）

本文件规定对话之间怎么分工。[BATCH.md](BATCH.md) 只说明搜索对话用的管线工具怎么用，不能替代这里的分工。

12-16 曾改成「一个编排窗 + 每题一个子代理」的五窗口方案，后来失控，现已退役。该方案原样保留在历史分支 `history/2026-12-16-five-window`（`f69e61b`），只作查阅。那段时间沉淀下来的台账、墓碑、`lessons`、审计档案和管线部件都留在 main 继续用。这些部件是各对话的工具，不能拿来替代对话分工。

## 钱磊原文

本地办公机上的对话分工：
1. idea 总管：统筹选题和方向。用 Codex 桌面端原生的开对话功能，按方向自动开搜索对话，不再由钱磊复制提示词手动开。给每个搜索对话定好方向和去重范围，并在对话之间转交摘要和方向外的线索。
2. 搜索对话：调研 idea，并做初步实验（立项双路查重 → Gate-0 → Tier-1）。每个大调研方向一个对话，由 idea 总管开，或由钱磊指定开。小的并行调研在对话内部用子 agent 或子对话。对话之间能交流，比如传摘要、转交方向外的线索。
3. 冷静评审对话：独立于搜索对话，只看原始证据，不看执行方的自述，防止单个对话产生幻觉。现在由初审、总控两个 hub 担任。
4. 总监控对话：常驻，盯所有卡和任务队列。推进中的实验，凡是要用卡的都算任务，按需排队。它能管理队列（调序、取消、改派），保证每张卡一直有活，又不挤爆。
5. 管线升级对话：钱磊直接跟它交流，在本地升级管线。它的改动推到 GitHub 开 PR，由 still.fail 上的主对话审查、回归，交 Astra 复核后合入。
6. 看得见、能点名：idea 总管开出的、或钱磊指定开出的搜索对话，都要在 GPT（Codex 桌面端）的左栏看得到；这些对话内部启动的子 agent，钱磊不需要看。钱磊能指定任一对话，把它摘出来交给别的 agent 评价。
7. 不约束算力、不加关卡：额度默认全开，管线持续跑。池子快空时自动补题，证伪了自动换题，等审时不空转。你的活是让算力分配合理、选题更准、推进更快，而不是设限。

开放搜索和重点方向的两个设计还是可以保留的，重点方向就是我人工开的特殊的搜索 idea 和进行实验的对话；开放搜索就是之前管线的自动化 auto research。

## 现行部署（钱磊 2026-12-18：回到 15 号的 Antigravity 五角色）

12-17 起全部搬到 Codex 后，各线、两个审稿服务、总监控先后停摆，巡检用的还是过期的部署副本，一直报假绿（诊断见 `docs/audits/2026-12-18_pipeline_restore.md`）。从 12-18 起回到 15 号的做法：五类对话都开在 Antigravity 上，左栏能看到。对话之间传话一律走共用信箱 `ar_mail.py`：发信方 `send`，收信方在后台挂着 `wait`，信一到就被唤醒。这样收件对话即使没打开也收得到，不再出现 15 号那种 `send_message` 投给未加载窗口、信躺在 `undelivered` 里的问题。`send_message` 只在对方确定在线时作补充。审稿票照旧走 `review_queue.json`，由审稿窗口挂 `--wait-reviews` 接收。要用卡的工作统一走 [GPU_QUEUE.md](GPU_QUEUE.md) 的任务队列。Codex 的计划任务已经停用，各目录标了 `RETIRED`，巡检不再把它们当告警。下文「各角色用什么工具」中关于 Codex 的说明暂停使用，保留下来是为了以后可能切回。

| 角色 | 几个 | 登记 | 常驻循环 | 不做 |
|---|---|---|---|---|
| 管线升级 | 1 | `pipeline_optimizer_id.txt` | 钱磊直接交流；改动推 `local/<主题>` 分支、开 Draft PR，与只读 Codex（`gpt-6.3-astra`）独立交叉复核获 `APPROVE` 后报钱磊确认合入，再用 `deploy_offline_queue.py`（`plan → deploy → verify`）受控部署到 `offline-queue\` | 不未经确认合入 main，不跑科研 |
| idea 总管 | 每专项 1 个 | `idea_manager_*_id.txt`（单总管 `idea_manager_id.txt`） | 用 ConversationService 开方向调研子对话（左栏可见），每个方向写清范围、去重边界和最相近的墓碑；收各线摘要，转交方向外线索；池子快空或某线证伪就开新方向或换题；核心判断前先 `resume` 专属持久 Codex 顾问 | 不跑实验，不审稿 |
| 方向调研子对话 | 每个大方向 1 个 | `--enroll-lane <线名> --cid` | 立项双路查重 → Gate-0 → Tier-1 → 送初审 → Tier-2 → 送总控；要用卡就 `gpu_queue.py submit` 入队，再挂 `wait`；送审后挂 `ar_mail.py wait` 或直接接着做下一题 | 不碰别的线的 state，不替审稿人结单 |
| 审查窗口·初审 / 审查窗口·总控 | 各 1 | `--bind-role auditor/controller --cid [--replace]` | 挂 `--wait-reviews --role <角色> --cid` 零 token 等单；每单只看原始证据，逐单 `--resolve-review` 并当回合 `send_message` 回执原线 | 不看执行方自述，不替执行方补证据 |
| 仓库管理（总监控） | 1 | `--bind-role monitor --cid [--replace]` | 盯住分发器计划任务 `AutoResearch-GPUQ-Dispatcher`；`schedule` 每 30 分钟跑一次 `--full-patrol --compact`；按告警催线（`NUDGE_REQUIRED`）、管队列（调序、取消、改派、重试）、转告未读信、提醒换窗 | 不跑 `next-actions`，不替审稿人结单 |

各角色的启动提示词见 `docs/prompts/roles/`（五个文件，开窗时直接复制使用）。

## 各角色用什么工具

| 角色 | 在哪 | 用的工具 | 不做 |
|---|---|---|---|
| idea 总管 | Codex 桌面端（GPT 包 watch-windows 0.2.3）；Antigravity 也可，此时只能开 Antigravity 对话 | 原生开对话，也负责开总监控和两个审稿对话；`ledger_cli.py lessons`、`status --active`、各线 `pool.jsonl` 和 `nv_lanes.json`，用来定方向和去重范围 | 不挂 watch/host，不跑 `next-actions`，不当审稿人 |
| 搜索对话·开放搜索 | Codex 的 GPT-B，或 Antigravity 开放窗 | 自动化管线：`research_consumer.py watch`→`next-actions`（Codex 用 `host`），自动补题 refill、`leads` 回流、`--peer-pool` 去重、`run_remote_experiment.py --node auto` | 不碰其他 state |
| 搜索对话·重点方向 | 钱磊指定方向：Codex 的 F/Dxx，或 Antigravity 方向窗 | 同一管线加 `--direction`；也可以像 15 号那样人工推进，步骤见下文「重点方向人工推进」 | 同上 |
| 冷静评审：初审 hub、总控 hub | 每个角色全机只有一个，在 Codex 或 Antigravity 都可，全部搜索对话共用 | Codex：各配 GPT 包的审稿服务，跑 `research_consumer.py hub-host`：没有票时不调用模型，每张票起一个新的 `codex exec`，只看原始证据写 verdict（总控 PASS 另写 checks），服务核对后在队列锁内结单；审稿对话本身负责登记、看护和抽查。Antigravity：`--bind-role` 登记后挂 `--wait-reviews --role <角色> --cid <本对话 ID>` 零 token 等单，逐单审、逐单 `--resolve-review` | 不看执行方自述，不替执行方补证据，不逐单代审 |
| 总监控 | Codex 或 Antigravity，全仓唯一（`--bind-role monitor`） | Codex 用对话内定时任务、Antigravity 用 `schedule`，每 30 分钟跑一次 `--full-patrol --compact`，用 `--batches` 看每个在跑的子 agent；队列管理见下节 | 不跑 `next-actions`/`watch`/`host`，不替审稿人结单 |
| 管线升级 | 本地，钱磊直接交流 | 推 `local/<主题>` 分支开 Draft PR；主对话审查，hahastudio 回归，独立复核后合入 | 不直推 main |

上表每个角色都可以在 Codex 或 Antigravity 上开，两边可以同时有对话在跑（钱磊 2026-12-17：管线以后在 Antigravity 和本地 GPT 上都跑）。Codex 侧的部署和提示词见 GPT 包 watch-windows 0.2.3（总监控 `04-monitor.txt`，审稿对话 `06-hub.txt`）。两边共用的规矩见下文「两个运行时同时跑」。

开窗即登记，所有搜索对话都登记进 `nv_lanes.json`：
- Antigravity 搜索对话开窗时运行 `wait_job_done.py --enroll-lane <名> --cid <会话 ID> --track "<方向>"`。线名已被另一运行时的对话占着时返回 `LANE_HELD_BY_OTHER_RUNTIME`（返回码 5），不会被顶掉；确认原对话已停，再加 `--replace <原 ID>` 接手，或换个线名。
- Codex 方向对话用 `ar_watch.py bind` 绑定真实 thread ID。宿主在第一次出现实际 state 时自动登记（`--runtime codex --state`），换批次时自动更新。
- 叫停时运行 `--retire-lane`。

## 重点方向人工推进

不走管线时，门禁一道不少，顺序如下：
1. 立项：`ledger_cli.py register`、查 `lessons`，按 AGENTS.md §4 做双路查重，写 `novelty_audit_log.json`。
2. 每次付费上卡前跑 `audit_preflight.py --strict <实验目录>`，要求 0 ERROR。
3. 跑 Gate-0 两段式探针（AGENTS.md §2.2，至少 2 条强基线，探针种子与留出种子互斥），过了再跑 Tier-1。
4. 送初审：把确认前证据写成该题该版本证据目录下的 `evidence.json`，内容口径同 `scripts/research_batch.py` 的打包（`id/version/brief/plan/probe/pilot`，有 `topic` 时一起带上），版本取这个包的摘要（同 `research_batch.digest`），证据一变就换新版本。然后在设了 `AUTO_RESEARCH_MODE=explore` 的子进程里，对共同的 `offline-queue` 运行：`wait_job_done.py --enqueue-review <题号> --role auditor --evidence-version <完整版本> --dir "<该题该版本证据目录的绝对路径>" --note evidence.json --cid <本对话 ID>`。
5. 初审 PASS 后才跑 Tier-2。
6. 送总控：在第 4 步的包里加上 `result`，写成 `evidence_result.json`，取新的版本，用 `--role controller --note evidence_result.json` 按同样方式登记。总控 PASS 前会自己写 `checks.json`。

同一版本重复登记不会改掉原来登记的路径：还在待审时返回 `ALREADY_PENDING`，已结单时返回 `ALREADY_RESOLVED`；已被新版本取代的旧版本返回 `STALE_REVIEW`（返回码 3）。路径或内容写错时，换新版本重送。

## 对话之间交流

所有线共用一份 `offline-queue`，里面有审稿队列、L40S 发号锁、战线表和信箱。一条消息只说一件事，附摘要、原文定位和证据路径；不群发。

- **同一运行时内**：照旧，Antigravity 之间用 `send_message`，Codex 之间用原生对话。
- **跨运行时，以及和 still.fail 之间**：用共用信箱 `scripts/offline_queue/ar_mail.py`（`send`、`ack`、`sync` 要在设了 `AUTO_RESEARCH_MODE=explore` 的子进程里运行；`inbox`、`wait` 不用）。
  - 地址：角色 `idea-manager`（单总管模式）、各已登记分总管独立地址（`idea_manager_im_<slug>_id.txt` → `im-<slug>`，如 `im-iclr`/`im-jepa`/`im-a2rsim`；或 `idea_manager_<编号>_id.txt` → `idea-manager-<编号>`）、`monitor`、`auditor`、`controller`、`upgrade`、`gpt`、`remote`（still.fail 主对话），或 `nv_lanes.json` 里活跃线的 `name`：Codex 线登记为 `GPT-B`、`GPT-F`、`GPT-D01` 这样，Antigravity 窗是它 `--enroll-lane` 时用的名字。写错或已退役的地址直接报错，不会投进没人看的箱子；`ar_mail` 按 `--to` 直投目标信箱，不自动改投。
  - 发：`ar_mail.py send --from <自己的角色或线名> --to <地址> --subject "<一件事>" [--body ... | --body-file ...] [--ref <证据路径>]`。正文不超过 4000 字，长材料写文件给路径。
  - 收：`ar_mail.py inbox --to <自己>`；处理完 `ar_mail.py ack --to <自己> <id>`。
  - **Antigravity 对话**：开窗后挂一个后台 `ar_mail.py wait --to <自己>`（`WaitMsBeforeAsync: 1000, NotificationTimeoutSeconds: 14400`），不耗 token，来信时结束并唤醒对话；读、处理、ack 后重新挂上。
  - **Codex 对话**：每轮开始先看一次 `inbox`。Codex 对话不能被后台进程唤醒，由总监控在巡检时转告（见下）。
  - **总监控**：`--full-patrol --compact` 有未读信时多出一行 `MAIL | unread <地址>=<封数>`，超过 60 分钟没处理报 `MAIL_STALE`。收件人在 Codex 上，用原生对话提醒它看信箱；在 Antigravity 上而一小时没醒，按掉线窗口处理（报钱磊换窗）。总监控的信由它自己每轮看。
- 方向外线索：先交给 track 对得上的线，不管它在哪个运行时；对不上的交给开放搜索。审稿票不走信箱，照旧走 `review_queue.json`。

## 远程和本地传话

still.fail 上的主对话（`remote`）和办公机之间，经 GitHub 上的专用分支来回，不需要钱磊转述：
- 办公机 → still.fail：`ar_mail.py send --to remote ...` 立即把信推到 `ar-mail/up/<id>`（推不上就留在本地，下次同步重推）。主对话的推送巡检看到后读信、处理，结论在 still.fail 对话里报给钱磊，需要办公机做的就回信。
- still.fail → 办公机：主对话把信推到 `ar-mail/down/<id>`（信里写明收件地址）。办公机上任何一次 `wait` 或总监控巡检都会顺带同步（全机共用一个 5 分钟限频），把信投进对应信箱后删掉远端分支，同一封不会投两次；地址不认识的投给总监控。
- 远端执行端（boden、平台 Colab）有异常时，经主对话回信给总监控。
- 仓库是公开的：信里不写密钥、密码、未发表的全文，只写结论和路径。
- 第一次使用前运行一次 `ar_mail.py sync` 建好信箱目录；没有信箱目录时巡检显示 `MAIL | off`，不做远程同步。有信箱目录后，`wait` 和巡检会顺带收远程信（删掉已投递的 `ar-mail/down/` 分支）。
- 同一封信重推得到同一个提交，网络中断后重推不会被拒；推送和收信各自只允许一个进程在做，其他进程跳过本轮，信留在发件箱等下一轮。

## 两个运行时同时跑

| 共用的东西 | 规矩 | 由谁保证 |
|---|---|---|
| 战线表 `nv_lanes.json` | 一个线名只属于一个对话。Codex 线之间交接用 `ar_watch.py rehome`；跨运行时接手必须 `--replace <原 ID>` | `--enroll-lane` 拒绝跨运行时顶替（返回码 5） |
| 初审、总控、总监控 | 每个角色全机一个，在哪个运行时都行。id 文件（`early_auditor_id.txt`、`lead_controller_id.txt`、`repo_manager_id.txt`）就是登记：Codex 审稿对话用 `ar_watch.py hub-bind`，其他运行时用 `wait_job_done.py --bind-role <角色> --cid <ID> [--runtime antigravity] [--replace <原 ID>]` | 已登记别人时两个命令都要 `--replace`；研究线和另一角色的 ID 被拒绝。被顶替的 GPT 审稿服务进 `REPLACED` 停审；`--wait-reviews --cid` 发现 id 文件不是自己时返回 6，停止接单 |
| 审稿队列 | 两边共用一份，版本化、锁内结单 | 未改 |
| 审稿是否有人接 | 巡检按 id 文件判断当前由谁审：GPT 审稿服务看它的心跳；其他运行时看 `--wait-reviews --cid` 写的心跳（90 分钟内算在岗）。不在岗且有待审票立即告警，在岗时待审超过 60 分钟才告警 | `--full-patrol` |
| L40S 发号、`--node auto` 选卡、boden 3 卡上限 | 两边同一套 | 未改 |
| 台账 | 只用 `ledger_cli.py` | 未改 |
| 换窗提醒与自接续 | Antigravity 优先按真实上下文 token（`550K` 软 / `750K` 硬，无 token 时 `1000 KB` 兜底），长度触线由本窗按 `00_common.md` 七步硬清单自主调 `ConversationService` 开新窗交接；Codex 看实际上下文占比（`60%`），通过 Codex 原生新线程 / `ar_watch.py rehome` 换窗 | `--full-patrol` |

已知的边界：
- Codex 对话不能被后台进程唤醒，它收信靠总监控转告或自己每轮看信箱；总监控在 Antigravity 上时，转告不到 Codex 对话，只能在巡检里看到 `MAIL_STALE`，报钱磊。
- Codex 的 Idea 总管只能开 Codex 对话；要开 Antigravity 方向窗，由钱磊在 Antigravity 开，开窗即 `--enroll-lane`。

## 看得见、能点名

- Codex 侧：idea 总管确认每个方向对话在左栏能看到，并回报链接。点名时，在该方向的控制目录运行 `ar_watch.py export <thread id>`，导出 `evidence.json`（原始材料的路径索引；不是正式审稿票里的同名证据包）和 `conversation.json`（对话记录）两份。先把 `evidence.json` 交给评价方，等它形成判断后再给 `conversation.json`。
- Antigravity 侧：总监控给出会话 ID、`C:\Users\33539\.gemini\antigravity\brain\<会话ID>`、state 路径、`sent_tickets.jsonl`、`agent_logs` 和实验目录。只给路径，不附结论。

## 总监控的队列管理（现状）

> 2026-12-18 起，用卡任务都走 [GPU_QUEUE.md](GPU_QUEUE.md)：仓库管理用 `gpu_queue.py list/prio/cancel/move/retry` 调序、取消、改派、重试；分发器在 L40S、空闲 4090/5090、本机 Colab、boden、平台 Colab 之间自动放卡，并能自愈（runner 掉线或远端仍在跑时自动续收）。下面的手工步骤只适用于不经队列、直接派出去的单。

- 取消：
  - boden 和平台 Colab 的单：在 `AUTO_RESEARCH_MODE=explore` 子进程里运行 `colab_remote.py cancel --job-id <ID>`。执行端收到后停掉，不是立即杀进程。
  - L40S 的待跑单：用 `QueueStore.mutate` 把它的 status 改成 `cancelled`。
  - 在跑的单：只按它自己的 pid 停。
- 取消标记只是请求，不是停机回执。改派或重排前，先核实以下几点，核不清就不重派：
  - 原作业确实没启动，或确实已经停了（看执行端回执、`colab_remote.py status`、L40S 队列）。
  - 原来的等待进程已经结束。
  - 原证据保留，由原方向对账。
- 改派：用新的 `--local-json` 和新的尝试，通过 `run_remote_experiment.py --node <目标>` 重派，并记下新旧作业的对应关系。同一实验的全部对比臂仍须在同一张物理卡上跑（G12）。
- 调序：L40S、boden、平台 Colab 目前都没有调序命令（未实现）。暂时按上面改派的步骤取消后重派。执行端侧的调序还要和远端执行端一起补。
- 卡要满又不挤爆：
  - L40S 保持有活：出现 `L40S_IDLE` 就查原因。
  - boden 最多 3 张卡，由执行端把关。
  - Codex 线的在途位用 `watch\<短码>\capacity.json`（带 `expires`）调整。
  - Antigravity 线让对应窗口调 `--max-active`。
