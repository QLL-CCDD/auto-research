# Antigravity → GPT 委托协议（GPT_BRIDGE）

钱磊 2026-12-18：选题、立项、初步实验和初步自查都在 Antigravity 方向调研子对话里做。推进实验后交审查窗口检查；没问题、有了雏形，再交给 GPT 复核、做实验验证或帮忙跑分支。GPT 的意见回传给方向线和审查窗口，方向线据此自动修改实验，继续推进，或判断是否终止。GPT 不找 idea。

两边只通过仓库文件、`ar_mail` 信箱（地址 `gpt`）和仓库管理的巡检交流。规则分开加载：Antigravity 的工作区规则是仓外 `C:\Users\33539\Desktop\auto\AGENTS.md`；Codex 在同一目录优先读自己的 `AGENTS.override.md`，不读 `AGENTS.md`。`AGENTS.override.md` 由 Codex 自己维护，Antigravity 不改。

## 什么时候委托

| 时机 | 委托方 | kind | 目的 |
|---|---|---|---|
| 初审 PASS 后、Tier-2 之前 | 方向线 | `cross_check` | 独立复核确认前证据：查最强反例、复算关键数值、找有没有漏掉的平凡基线 |
| Tier-2 跑完、送总控之前或之后 | 方向线或总控 | `validate` | 在另一张卡或另一套种子上复现主结果 |
| 有几个改法要并行试 | 方向线 | `branch_run` | 每个分支一份委托，GPT 在独立分支上实现并入队跑 |
| 结果看不懂，或卡在瓶颈 | 方向线 | `analyze` | 分析原始数据，给出改进方向，必须附证据 |

委托不是门禁：初审和总控照常结单，GPT 的回执作为附加证据交给审查窗口参考。

## 委托（方向线写）

1. 在实验目录下建 `gpt/<请求号>/request.md`（不超过 4 KB），请求号如 `NV12-03-cc1`。开头写清以下字段：

   ```markdown
   ---
   id: NV12-03-cc1
   kind: cross_check | validate | branch_run | analyze
   topic: NV12-03
   from: NV12            # 回执寄回的地址（线名或 auditor/controller）
   evidence: [experiments/nv12_03_x/review/<版本>/evidence.json, experiments/nv12_03_x/results/stage0_probe.json]
   budget_gpuh: 1.0       # 上限；0 表示只读分析
   allowed: [读源码与结果, 复算, gpu_queue 入队 <=N 个任务, 新建分支 gpt/NV12-03-*]
   forbidden: [改台账, 结审稿票, 改原实验目录的 results/, 推 main]
   deliverables: [reply.md 结论与证据, reply.json]
   due: 2026-12-19 12:00
   ---
   要回答的问题（逐条，可证伪）……
   ```

2. 发信：
   ```powershell
   $env:AUTO_RESEARCH_MODE='explore'
   python -X utf8 Q\ar_mail.py send --from <线名> --to gpt --subject "[GPT委托][cross_check] NV12-03 <一句话>" --ref experiments/nv12_03_x/gpt/NV12-03-cc1/request.md
   ```

3. 方向线不空等：继续做别的题。回执会寄到线名信箱，`gpu_queue.py wait --lane <线名>` 收到信会唤醒对话。

## 回执（GPT 写）

在同一目录写 `reply.md`（结论在前、证据路径在后）和 `reply.json`：

```json
{"id": "NV12-03-cc1", "kind": "cross_check", "verdict": "OK | ISSUES | BLOCKED | DONE",
 "summary": "一句话结论", "findings": [{"claim": "...", "evidence": "路径#行或键", "severity": "fatal|major|minor"}],
 "next": ["建议的下一步（可证伪）"], "artifacts": ["新结果或分支名"], "gpuh": 0.4}
```

然后 `ar_mail send --from gpt --to <from> --subject "[GPT回执][<kind>] <topic> <verdict>" --ref <reply.md>`，并 ack 委托信。

## 方向线收到回执后

- `OK` / `DONE`：把 `reply.json` 路径写进下一版证据包（`make_evidence.py build` 的 `topic` 或说明里），继续推进。
- `ISSUES`：逐条处理 `findings`，属于数据问题的修实验，属于主张过宽的收窄主张。处理完换新证据版本，必要时重送初审。出现 `fatal` 且无法修复时，按门禁止损。
- `BLOCKED`：看原因。环境或资源问题交仓库管理；委托写得不清楚就改写后重发。
- 是否终止由方向线根据证据判断，结论记入交卡摘要并发给 `idea-manager`。

## 仓库管理

- 巡检第 [8] 段多一行 `GPTB | host=up/DOWN running=…`。信箱里有委托、但宿主心跳超过 5 分钟时，报 `GPTB_HOST_DOWN`。
- GPT 入队的任务在队列里显示为 `lane=gpt`，和其他任务一样排队、调序。

## GPT 委托宿主（Antigravity 侧部署）

Codex 对话不能被后台进程唤醒，Codex 自己的规则也不允许它另开监听。所以由 Antigravity 侧负责「把委托交到 GPT 手上」这一步：
- `offline-queue\gpt_bridge_host.py` 由计划任务 `AutoResearch-GPT-Bridge` 每分钟跑一轮（`gptb_tick.pyw`）。信箱里没有 `[GPT委托]` 信时不做任何事，零 token。
- 每份委托起一次 `codex exec`：工作目录为仓外 `auto`，这样 Codex 加载的是它自己的 `AGENTS.override.md`；沙箱为 `workspace-write`，可联网；模型取 `offline-queue\gpt_bridge.json`，默认 gpt-6.3-astra high。
- 宿主核对 `reply.json` 后，代发回执信并 ack 委托信。失败重试 1 次；第二次仍失败就写一份 `BLOCKED` 回执寄回。
- 停用：`Disable-ScheduledTask AutoResearch-GPT-Bridge`，或在 `gpt_bridge.json` 中写 `{"enabled": false}`。不是 `[GPT委托]` 的信留在信箱里，给 GPT 桌面对话或钱磊处理。
