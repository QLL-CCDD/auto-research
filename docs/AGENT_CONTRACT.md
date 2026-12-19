# 执行代理交付契约（host / hub-host 启动的任何运行时）

适用对象：`research_consumer.py host` 与 `hub-host` 启动的代理，例如 GPT 命令行。Antigravity 子代理也按同样的字段交付。字段的最终依据是 `scripts/research_batch.py` 里的 `screen / ready / validate_probe / card`，本页只是摘要。

## 通用规则

- 请求文件只读。顶层 `key` 原样复制到回执里。
- 回执只写到简报给出的路径。独立运行 `next-actions --format generic`（没有 host）时，给的就是正式路径。host 模式下，这是本次 attempt 的专属路径 `<stage>.attempt-<id>.json`，**不要写正式回执 `<stage>.json`**。正式回执由宿主在你以 0 退出、并且回执校验通过之后才发布；代理直接写的正式回执会被移到一边，该单冻结待核。
- 回执写一个 JSON 对象，UTF-8，不带 BOM。先写同目录的临时文件，再用 `os.replace` 替换。不要用 stdout 代替回执。
- 不写 claim，不写队列，不写 `checks.json` 的正式位置，不派与本请求无关的作业。
- 全部完成才以 0 退出。非 0 退出、超时、回执缺字段，都会让该单冻结（`NEEDS_RECONCILE`），并继续占着槽位和预算。
- 若已明确需要对账，在原 attempt 留下 `key`、顶层 `"status": "NEEDS_RECONCILE"`、故障原因和证据路径，按失败退出。缺依赖、登记失败、Git 同步失败及未实际测量都不能补写零成功率、零费用或科学否决。即使执行器误报退出码 0，宿主也拒绝把这种记录提升为正式回执。原单继续占位，其他可用槽位照常推进。
- 布尔值用 JSON 的 `true` / `false`，数字用 JSON 数字，不要写成字符串。成功率一律用 0–1 的小数。成本单位是 GPUh。
- 可选 `leads`：scope、probe、confirm 回执都可以附上做的过程中发现、本题范围外、尚未解决且有证据的新问题，最多 3 条，每条 `{"topic": 一句话问题, "evidence": 证据文件路径, "why_unsolved": 为什么现有工作没解决}`。没有证据路径的不写。它不影响本单验收，格式不对的条目直接忽略；编排窗去重后决定是否另立新题。不要为此偏离本题。

## scope（立项，0 GPU）

先看请求里的 `hints`（最相近的 L0 墓碑及其死因），再查 `python -X utf8 scripts/ledger_cli.py lessons --query "<关键词>"`。题意不明时不要凭 ID 猜。

```json
{"key": "<原样>",
 "brief": {"loss": "谁在什么条件下损失多少，附出处", "prior": "最强近邻的原文定位",
           "gap": "近邻没解决的部分", "baseline": "同预算的平凡/强基线", "falsifier": "一个能推翻主张的最小对照",
           "covered": false, "crowding": 3},
 "plan": {"experiment": "experiments/<slug>", "axis": "主轴", "unit": "pp", "target": 7.0, "minimum": 5.0,
          "guard": "护栏", "split": "探针集与留出集如何互斥", "cost_cap": 6.0, "stop": "止损条件",
          "statistical": false}}
```

- brief 的五个字段（loss/prior/gap/baseline/falsifier）**都要写**。近邻已经覆盖时：`covered: true`，只交 brief，不写 plan。证据不足时：查不到的字段写“未知”，`covered: false`，省略 plan，这一题会判 HOLD。五项都有实质内容且未覆盖时，必须交完整 plan。
- `target ≥ minimum`，`cost_cap ≥ 0`。`experiment` 必须是仓库根下 `experiments/` 的直接子目录。当天要 `ledger_cli.py register`，并写好 `novelty_audit_log.json`（要求见下文“两路独立查重”）。
- `crowding` 是近 12 个月同任务、同约束、同失效机制的直接近邻数。没查就写 `null`，不能写 0。

### 两路独立查重

1. 先跑 `python -X utf8 scripts/batch_novelty_fetch.py --out-dir experiments/<slug> --title "..." --abstract "..." [--benchmarks "B1,B2,B3"] --query "q1" ...`，生成 `novelty_prefetched_digest.md`。
2. 两路检索必须**互不共享上下文**。没有子代理工具时，用 `AUTO_RESEARCH_AGENT_CMD` 里同一个代理程序，各起一个独立进程（先展开模板里的占位符）。两个进程只共享题目和 digest，各自写自己的结果文件，不互看结论，不再递归派生，不写主回执，不派 GPU。
3. 合并两路结果，总计至少 10 条查询、至少 2 个 searcher。跑 `--verify-ids`，再用 `--build-audit-log -` 落盘：stage 写 ideation 或 gateA，`openreview_attribution_clean: true`，`high` 重叠项要写 `cited:true` 和 `delta_boundary`。结论为 RED 时，只交 `covered: true` 的 brief 并止损。
4. 断网，或者只跑出一路时，不要补造结果，直接以非 0 退出。

## probe（Gate-0 探针，加 Tier-1）

```json
{"key": "<原样>",
 "probe": {"inputs": {"oracle_or_nominal_sr": 0.82, "baseline_srs": {"pid": 0.52, "sac": 0.49},
                      "probe_seeds": [11, 12], "tier1_holdout_seeds": [101, 102, 103],
                      "probe_state_ids": ["<seed11 初态指纹>", "<seed12 初态指纹>"],
                      "holdout_state_ids": ["<seed101 初态指纹>", "<seed102 初态指纹>", "<seed103 初态指纹>"]},
           "ours_sr": 0.63, "ablation_sr": 0.53, "duel_passed": true,
           "source": "experiments/<slug>/results/stage0_probe.json"},
 "pilot": {"passed": true, "source": "experiments/<slug>/results/tier1_pilot.json", "cost": 2.0, "confirm_cost_cap": 3.0}}
```

- `inputs` 必须含上面 6 个键，填 `tier1_harness.evaluate_gate0_probe` 的**真实入参**（指纹数与各自 seed 数相同，两组之间不得重复），不要填它的返回值。函数返回里的 `all_baselines_sr` 和入参 `baseline_srs` 名字不同。
- 至少要有两个不同的强基线。探针 seed 和留出 seed 都不能为空，且互斥；每个 seed 对应一个真实初态指纹。
- Stage-0a 不过就停：只交 `probe`（`duel_passed: false`，并写 `cost`：到此为止的累计 GPUh，非负数字，计入批次预算），不开 Tier-1。过了，就在同 seed 上做双净胜，再跑 Tier-1，交 `pilot`。
- `pilot.cost` 是到目前为止的累计 GPUh。`cost + confirm_cost_cap` 不能超过 `plan.cost_cap`。统计题要附完整的 `pilot.g37`。
- 交回执前，`experiments/<slug>/audit_manifest.json` 要写好对应的 headline；confirm 请求发出前会对它做严格预检。
- 远端派单只走 `scripts/offline_queue/run_remote_experiment.py`，用法见 `REMOTE_RUN.md`。首次探针加 `--stage probe`，先 `--dry-run` 一次。只有本次 rc=0、且输出 `REMOTE_JOB_HARVESTED`，才算结果。超时会保留 `.pending`，用同参数、同结果路径续收；没核清之前，不要换路径重派。基础设施故障不能写成科学 STOP。

## confirm（Tier-2 留出确认）

```json
{"key": "<原样>",
 "result": {"headline": "audit_manifest.json 里唯一同名的主项", "estimate": 8.4, "ci": [5.8, 11.0],
            "source": "experiments/<slug>/results/raw_metrics.json#primary_net_gain",
            "worst": "最差切片及其数值", "guard_ok": true, "cost": 4.6}}
```

- 只在冻结的留出集上跑，本阶段新增的花费不超过 `confirm_cost_cap`。先更新清单和原始数据，再交回执。
- `estimate` 用计划里的同一单位，是带符号的效应：清单里有 `baseline_sr` 时，等于 `method_sr - baseline_sr`；单位是 fraction 时再乘以 100 换成 pp。允许的绝对误差是 0.005。
- `ci` 是从小到大的两个数。`cost` 是包含前面各阶段的累计 GPUh，满足 `pilot.cost ≤ cost ≤ pilot.cost + confirm_cost_cap`。

## refill（补题，0 GPU）

请求 `_refill/rNNN/refill.request.json` 给出 `pool`（本线池子）、`want`（建议补几道）、`pool_ids`（池里已有题号）、`peer_pools`（其他线池子，只读）和 `state`。

```json
{"key": "refill@r001", "candidates": [
  {"id": "G-B-17", "version": "v1", "topic": "谁在什么条件下损失什么（一句话）。最强近邻：<论文+原文定位>；强基线：<两条>；最便宜反证：<实验与停止条件>；来源：<lead_id 与证据路径，若有>"}
]}
```

- `candidates` 必须是列表，可以为空（没找到值得做的）。每项只有 `id`（字母开头，可含字母、数字、`_.-`）、`version`（默认 `v1`）和非空 `topic`。背景全部写进 `topic`；不交 `brief`，立项阶段会独立写 brief 并做双路查重。
- 管线只追加净新增：题号或去术语后的问题指纹已在本池、本 state、`peer_pools` 或 L0 墓碑题号里的，只计数忽略。一张补题单没有净新增时，下一张会退避（30 分钟起，逐次翻倍，最长 4 小时）。
- 先跑 `research_consumer.py leads --state <state>` 处理待结线索：入池的写成候选（`topic` 里注明 `lead_id` 与证据路径），每条都用 `lead-done` 记 `pooled:<新题号>` 或 `dropped:<理由>`。
- 不要自己改池子文件，不开 GPU，不建实验目录。新题之后照常由 scope 做双路查重。

## 分阶段推进与回执补充

以下是 Codex 执行端的交付要求。按 [Codex 分阶段推进与贡献判断](CODEX_STAGE_REVIEW.md) 选择主轴和最小判别。初审与常规实验不做模拟审稿。成熟度不替代原门槛。

探针通过须有同种子 `ours_sr`、`ablation_sr` 两个 [0,1] 有限数，或按事前方案交替代指标的两侧实测。替代示例 `"duel_alt":{"metric":"ms","direction":"lower","ours":2,"ablation":4,"baselines":{"pid":5,"ppo":6}},"duel_alt_ratio":2`。基线名称与 inputs.baseline_srs 一致，数值为正。lower 取最小对照值除以本方法，higher 取本方法除以最大对照值，对照包含消融。提供两套字段时都要完整。仅有通过标记或倍率不放行。失败沿用原成本回执，缺证先核原件，不重派。

审核 verdict 保留 reason 和 report，HOLD/STOP 必填具体原因和报告位置。可附短字符串 scope、missing、retain、next_action、alternative、risk 和 stage（P0 至 P5），分别写受影响层次与主张、缺件、可保留成果、最小建议与出口、备选、风险和成熟度。无需填写无关项。建议不触发补测。

### 区分正式票据与 GPT 委托

上文的阶段文件约定适用于研究路由器启动的执行代理。部署了 GPT 委托桥时，另按该桥的请求和回执协议办理。先核实际入口，避免把同一工作交给两个宿主。

- 同机委托由发起方把请求和证据放到约定路径，向 `gpt` 信箱发引用。单纯提交 Git 文件不会唤醒 GPT。跨机传话需要单独的收发与同步服务，收件端还须能读到相同版本的证据。不得将本机绝对路径当作远端可读证据，公共仓库不传私密数据。
- `analyze` 只分析现有证据。`cross_check` 在独立初审通过后、确认前复核。只读委托按宿主要求返回结构化结果，由宿主代写和投递，执行端不另发信或确认收件。缺正式票据的意见不得结单，委托回执不能代替独立初审或总控裁决。
- `validate` 和 `branch_run` 先核任务范围、阶段、输入与留出、独立批准、可写位置、预算和在途记录。实现、用卡和变更切分分别授权。缺件或权限冲突时返回 `BLOCKED` 并指出缺项。超时先核对原作业，不能重复提交。
- 结果须对应同一请求、尝试和证据摘要。消息送达、真实执行、回执验收和发起方读取分别留证。查看运行情况时，明确区分模拟回归和真实往返。

## hub：初审（auditor）

读取同目录的 `ticket.json`，把其中的 `idea_id`、`role`、完整 `evidence_version`、`attempt` 原样回填到 verdict 里：

```json
{"idea_id": "...", "role": "auditor", "evidence_version": "...", "attempt": "...",
 "verdict": "PASS", "report": "<复核记录路径>", "reason": "一行理由"}
```

- 只读 `evidence.json` 及其中引用的原始来源，不读执行者的自述。确认前的证据充分、预算也可行，才给 PASS；缺证据给 HOLD；被证伪给 STOP。
- 不要自己结单，不改队列，不派实验。

## hub：总控（controller）

- 读 `evidence_result.json`，以及原始文件、清单数值、最强反例和最差切片。
- 只有判 PASS 时，才先把 checks 写到简报给出的 **attempt 目录**，再写 verdict：

```json
{"independent": true, "fair": true, "replayed": true, "novel": true, "holdout": true,
 "objection": "最强反方意见", "report": "<复核记录路径>",
 "evidence_version": "<完整版本>", "reviewer": "<ticket 里的 reviewer>"}
```

- 要出 WRITE_CANDIDATE，五个布尔值都必须为 true。有有效反例时，判 STOP，或在 checks 里写 `refuted: true`。
- 没有单项补测时**不要写 `one_test` 这个键**（也不要写 null）。区间跨过最低线、并且只剩一个疑点时，写 `one_test`：`{"test": "...", "cost_cap": 1.5, "if_pass": "...", "if_fail": "..."}`，其中 `cost_cap` 为数字，且不超过剩余预算。
- 字段缺失或类型不对时，宿主不会结单，这张单进入冷却。
