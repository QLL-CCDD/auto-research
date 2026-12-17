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

**新立项的独立判断**　请求 `item.paper_required=true` 或含 `item.paper` 时，逐题按下面的论文标准做反方评估。补题提供假说，立项需重新读原文并量化缺口。双路去壳查重维持独立，先给题意和预取材料，避免向两路传入建议结论。若输入没有 `paper`，在 `brief.paper` 补齐下文同名结构。不得改动已冻结的输入。旧请求无上述标志时沿用原契约。

满足以下条件才把 `brief.paper_review.verdict` 设为 `test`，并按原规则提交计划。该结论只允许进入探针门禁。

| paper_review 字段 | 立项必须回答 |
|---|---|
| `evidence`、`source`、`loss_value`、`unit` | `local_replay` 代表已有可复算实测，`matched_public` 代表同条件公开原始证据。给路径或链接与表行、具体条件、分母和正的损失量及单位。区分总体失败与可归因、可挽回的部分。不能拿相邻任务数字、总体失败率或计划阈值充当机制缺口。 |
| `boundary` | 最强近邻已经做到哪一步，为什么此条件下仍会失败。核实录用状态，保留预印本与匿名评审出处。 |
| `objection`、`control` | 最可能导致拒稿的具体理由，以及如何用同信息、同算力、同训练数据的强原版和简单方法裁决。针对 JEPA 同时设直接监督、无潜预测消融，防止把额外标签或历史当成方法增益。 |
| `negative`、`holdout` | 预先写明在哪些条件不应有增益、如何构造负对照、独立留出哪类条件，以及什么结果迫使缩小或撤回主张。 |
| `feasibility` | 给出可核的环境版本、基线复现路径、观测与配对可行性、预算内最小实验。中间指标必须连接最终任务指标。 |

近邻已覆盖沿用 `covered=true` 停止。缺证、无法排除简单解释或缺少低成本验证路径时，五项 brief 照填，未知写“未知”，`covered=false`，加 `"paper_review":{"verdict":"hold","objection":"具体缺口与最小补证"}`，省略 plan。不得用基础设施失败作科学结论。有效回执缺少必需论文证据会 HOLD，不生成付费请求。仅字段齐全不能证明证据真实，独立初审与总控仍需核对。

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
  {"id":"G-B-17","version":"v1","topic":"谁在何种条件下受什么损失，拟改变哪个决策",
   "paper":{
     "hypothesis":"去掉环境名后的因果或技术假说，同一假说的多项验证沿用同一句",
     "importance":"哪些使用者受影响，实际后果和缺口证据线索",
     "anchor":{"venue":"会议及年份","url":"https://example.org/paper","locator":"表或节","finding":"借鉴的已录用工作及理由"},
     "nearest":{"url":"https://example.org/prior","locator":"表或节","finding":"最强近邻已经解决什么"},
     "delta":"近邻在什么条件下遗漏什么，组合两种方法为何会产生新预测",
     "simple":"调优原版与最强简单解释",
     "prediction":"假说成立时，哪一组相对哪一组会发生什么差异",
     "falsifier":"最便宜的裁决实验与停止条件",
     "transfer":"主实验和留出验证如何检验不同推论，写明环境或数据可用性"
   }}
]}
```

- `want` 是建议量。允许同批调研多个彼此独立的问题，各自形成完整主张。不要拆分同一主张的任务、指标、基准或消融来填满配额。`candidates` 可少交或为空。题号遵守原编号规则，版本默认 `v1`。不得代交 brief 或 plan。
- 请求含 `paper_policy=1` 时，每项都须带上表的 `paper`，示意 URL 与字段说明须替换为可核的原文和具体内容。先从 P-Accept 取已录用近邻，精读最相关的原文和有后续使用证据的工作，再查新预印本、公开代码及反例。录用参照和最强近邻可以是同一篇。不把陌生术语、低相似度、少量检索命中或模型打分当创新证据。以可验证的小贡献为目标，无需宏大主张。
- 新协议还会按去标点、空格及大小写的 hypothesis 跨本轮和已读池去重，记录 `refills.<轮次>.paper_rejections`。同义改写由立项查重判别。旧补题请求仍可交原三字段，后续新立项需补论文证据。
- 管线只追加净新增：题号或去术语后的问题指纹已在本池、本 state、`peer_pools` 或 L0 墓碑题号里的，只计数忽略。一张补题单没有净新增时，下一张会退避（30 分钟起，逐次翻倍，最长 4 小时）。
- 先跑 `research_consumer.py leads --state <state>` 处理待结线索：入池的写成候选（`topic` 里注明 `lead_id` 与证据路径），每条都用 `lead-done` 记 `pooled:<新题号>` 或 `dropped:<理由>`。
- 不要自己改池子文件，不开 GPU，不建实验目录。新题之后照常由 scope 做双路查重。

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
