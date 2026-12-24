# Antigravity → GPT 委托协议（GPT_BRIDGE · 2026-12-20 加固版）

选题、立项、初步实验和初步自查都在 Antigravity 方向调研子对话里做。推进实验后交审查窗口检查；有了雏形，再通过结构化权限合同委托 GPT 复核、分析、复现或跑分支。GPT 不找 idea，不替审稿窗口结单，不直接改台账等级。

两边只通过仓库文件、`ar_mail` 信箱（地址 `gpt`）和仓库管理巡检交流。规则严格分离：Antigravity 读仓外 `C:\Users\33539\Desktop\auto\AGENTS.md`；Codex 读自己的 `AGENTS.override.md`（由 Codex 维护，Antigravity 不读不改）。

---

## 一、四类委托的最小权限合同（由宿主代码级强制执行）

| kind | 允许时机与必填输入 | 最小权限与宿主强制约束 |
|---|---|---|
| `cross_check` | 初审 PASS 后、Tier-2 确认前；需冻结证据与反例问题 | **只读（`--sandbox read-only`，禁联网）**、`budget_gpuh: 0`；禁执行者自审；由宿主核验后代写 `reply.json`/`reply.md` |
| `analyze` | 已有结果或卡瓶颈；需版本、数据路径与待判别问题 | **只读（`--sandbox read-only`，禁联网）**、`budget_gpuh: 0`；只输出分析与可证伪建议（附最小验证与停止条件），不执行建议 |
| `validate` | 明确交接的复现；必填 `stage: probe\|confirm`（`confirm` 默认直接复用 `review_queue.json` 已有真实独立初审 PASS；若显式指定 `auditor_pass_ref` 或 `evidence_version` 则严格校验文件存在、题号、版本与非自审身份）与比较口径 | `budget_gpuh > 0`；**禁改留出切分或种子**（除非授权计划显式含 `seed_override_authorized`）；整组对比同卡（G12）；`allow_write: false` 时强制 `--sandbox read-only` 且禁上卡 |
| `branch_run` | 并行试改法；每分支独立请求，必填 `isolated_workdir` 或 `branch`（如 `gpt/<topic>-<short>`）与共享预算上限 `shared_budget_cap` | 实现权限（`allow_write`）与上卡权限（`allow_gpu`）分离；**`allow_write: false` 时强制落盘 `--sandbox read-only` 且禁上卡/禁联网**；仅写隔离区，禁改原 `results/` 或推 `main`；同题多分支累计预算受硬上限约束 |

未满足权限合同的请求（路径越界/`..` 逃逸、跨题路径、发件身份不符、过期 `due`、零预算请求上卡、未授权改种子、分支累计超限、自审、同请求键不同证据摘要），宿主**零实派**直接生成 `BLOCKED` 回执并列明缺项。任意 `kind` 若填写 `isolated_workdir` 或 `branch`，必须使用仓库内正斜杠（`/`）相对路径，且禁止填写 `main`、`origin/main` 或 `.git/...` 路径（`local_handoff` 写模式须为仓库根下至少两级的嵌套路径）。

---

## 二、委托写法（方向线写）

在实验目录下建 `gpt/<请求号>/request.md`（≤4 KB），使用严格 front-matter（保留路径中的 `#行号` / `#键` 定位）：

```markdown
---
id: NV12-03-cc1
kind: cross_check
topic: NV12-03
from: NV12
evidence: ["experiments/nv12_03_x/review/<版本>/evidence.json", "experiments/nv12_03_x/results/stage0_probe.json#probe_receipt"]
budget_gpuh: 0
due: 2026-12-21 12:00
---
1. 核对 Oracle 种子与留出集是否严格互斥。
2. 指出最强替代解释或遗漏的平凡基线。
```

发信后不空等（继续推进别的工作）：
```powershell
$env:AUTO_RESEARCH_MODE='explore'
python -X utf8 Q\ar_mail.py send --from <线名> --to gpt --subject "[GPT委托][cross_check] NV12-03 <一句话>" --ref experiments/nv12_03_x/gpt/NV12-03-cc1/request.md
```

---

## 三、回执与唯一发信约定（消除双重回信与旧回执）

- **GPT 只交产物，禁止自己调 `ar_mail send` 或 `ar_mail ack`**，由宿主唯一验收集成、发回执信并 ack 委托信。
- **隔离 `attempt` 目录与机器字段自动绑定**：每次执行分配唯一 `attempt_id`，宿主只验收本轮隔离产物（`sandbox_mode=read-only` 时从最终输出 JSON 经宿主代写；`workspace-write` 时写入 `<请求目录>/attempts/<attempt_id>/reply.json` 与 `reply.md`），要求 `rc == 0` 且 `id`/`verdict` 合法。`kind`、`attempt_id`、`evidence_digest` 由宿主基于本轮隔离尝试自动绑定（不强制 GPT 手工抄写）；若回执主动提供了这些字段但与当前任务冲突，仍严格拒收。
- **结果卡决策四元字段（P2-03）**：`summary` 与 `next` 直接指向行动——「能支持什么｜最强反例｜下一项及成本｜两种结果各怎么做」；若两种结果不改变行动则删去补测建议。
- **超时与重启防重派**：发生超时或宿主重启时，先查 `gpu_tasks.json` 是否仍有该请求在跑或待跑作业；若有则置 `reconcile_needed` 挂起对账，绝不盲重派。失败兜底成本显式标 `"gpuh": null, "gpuh_status": "unknown"`，不写 `0.0` 掩盖未知消耗。
- **迟到重大反证**：若 `findings` 含 `severity: "fatal"`，宿主在回执标 `[LATE_FATAL_REAUDIT]` 并抄送 `auditor` 与 `monitor` 触发对应版本重审；原收件线已退役时自动转交 `monitor`。

---

## 四、配置、心跳与状态分离（宿主运维）

`offline-queue\gpt_bridge_host.py` 由计划任务 `AutoResearch-GPT-Bridge` 每分钟跑一轮（`gptb_tick.pyw`），无 `[GPT委托]` 时零 token：

- **配置文件（只读，永不被宿主覆写）**：`offline-queue\gpt_bridge_config.json`（可选字段：`enabled`, `codex`, `model`, `effort`, `timeout_s`, `max_parallel`, `max_attempts`, `topic_branch_budget_cap_gpuh`）。配置损坏或 `enabled` 非布尔时宿主立即停止新增派发并在巡检报 `CONFIG_ERROR`。
- **心跳文件（宿主专写）**：`offline-queue\gpt_bridge_heartbeat.json`。
- **状态文件**：`offline-queue\gpt_bridge_state.json`（按业务请求键 `by_request_key` + `evidence_digest` 去重）。
- **停用**：`Disable-ScheduledTask AutoResearch-GPT-Bridge`，或在 `gpt_bridge_config.json` 中写 `{"enabled": false}`。
