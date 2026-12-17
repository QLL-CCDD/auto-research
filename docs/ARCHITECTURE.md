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

## 各角色用什么工具

| 角色 | 在哪 | 用的工具 | 不做 |
|---|---|---|---|
| idea 总管 | Codex 桌面端（GPT 包 watch-windows 0.2.3） | 原生开对话，也负责开总监控和两个审稿对话；`ledger_cli.py lessons`、`status --active`、各线 `pool.jsonl` 和 `nv_lanes.json`，用来定方向和去重范围 | 不挂 watch/host，不跑 `next-actions`，不当审稿人 |
| 搜索对话·开放搜索 | Codex 的 GPT-B | 自动化管线：`research_consumer.py watch`→`next-actions`（Codex 用 `host`），自动补题 refill、`leads` 回流、`--peer-pool` 去重、`run_remote_experiment.py --node auto` | 不碰其他 state |
| 搜索对话·重点方向 | 钱磊指定方向：Codex 的 F/Dxx | 同一管线加 `--direction`；也可以像 15 号那样人工推进，步骤见下文「重点方向人工推进」 | 同上 |
| 冷静评审：初审 hub、总控 hub | Codex 桌面端的两个审稿对话，全部搜索对话共用 | 各配 GPT 包的审稿服务，跑 `research_consumer.py hub-host`：没有票时不调用模型，每张票起一个新的 `codex exec`，只看原始证据写 verdict（总控 PASS 另写 checks），服务核对后在队列锁内结单。审稿对话本身负责登记、看护和抽查 | 不看执行方自述，不替执行方补证据，不逐单代审 |
| 总监控 | Codex 桌面端，全仓唯一 | 对话内定时任务每 30 分钟跑一次 `--full-patrol --compact`，用 `--batches` 看每个在跑的子 agent；队列管理见下节 | 不跑 `next-actions`/`watch`/`host`，不替审稿人结单 |
| 管线升级 | 本地，钱磊直接交流 | 推 `local/<主题>` 分支开 Draft PR；主对话审查，hahastudio 回归，独立复核后合入 | 不直推 main |

2026-12-17 起 Antigravity 不再使用，上表各角色都在 Codex 桌面端运行，部署和提示词见 GPT 包 watch-windows 0.2.3（总监控 `04-monitor.txt`，审稿对话 `06-hub.txt`）。Antigravity 旧方向窗由总监控盘点后退役，在途题由 idea 总管按方向交给 Codex 的线，从当前阶段人工推进。

开窗即登记，所有搜索对话都登记进 `nv_lanes.json`：
- Antigravity 搜索对话开窗时运行 `wait_job_done.py --enroll-lane <名> --cid <会话 ID> --track "<方向>"`。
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

- 同一运行时内定向传话：Antigravity 之间用 `send_message`，Codex 之间用原生对话。一条消息只说一件事，附摘要、原文定位和证据路径。
- 不同运行时之间不能直接传话。方向外线索交给同一运行时里 track 对得上的对话；对不上的，交给同一运行时的开放搜索。审稿票走共用的 `offline-queue\review_queue.json`，hub 自己醒来接单。
- 所有线共用一份 `offline-queue`，里面有审稿队列、L40S 发号锁和战线表。

## 看得见、能点名

- Codex 侧：idea 总管确认每个方向对话在左栏能看到，并回报链接。点名时，在该方向的控制目录运行 `ar_watch.py export <thread id>`，导出 `evidence.json`（原始材料的路径索引；不是正式审稿票里的同名证据包）和 `conversation.json`（对话记录）两份。先把 `evidence.json` 交给评价方，等它形成判断后再给 `conversation.json`。
- Antigravity 侧：总监控给出会话 ID、`C:\Users\33539\.gemini\antigravity\brain\<会话ID>`、state 路径、`sent_tickets.jsonl`、`agent_logs` 和实验目录。只给路径，不附结论。

## 总监控的队列管理（现状）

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
