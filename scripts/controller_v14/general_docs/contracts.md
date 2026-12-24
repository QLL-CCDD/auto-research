# 通用委托 · 最小填写说明

[入口和投递顺序](launch.md)由 Antigravity 方向窗办理。下文 ref 均为 `{path,sha256}`，默认以 auto-research 为根的正斜杠相对路径和原件字节的小写 SHA-256，授权与换窗原件以 offline-queue（Q）为根。UTF-8 JSON 不带 BOM。模板只示范结构，示例中的名字、指标、ID、时间、URL、判断和摘要都不能作为证据。

## 方向窗负责的输入

字段示例可对照[交接包](../general_examples/handoff.json)、[授权记录](../general_examples/authorization.json)、[独立调研](../general_examples/research.json)和[红灯](../general_examples/hold.json)。所有示例均无效，不能直接登记。

- register 用 `{schema_version:1,topic,direction,direction_session,owner,experiment_dir,subject,budget,scope,novelty,authorization,independent_review,evidence,initial_request}`，并**推荐填写 `acceptance_thesis`**（支持非空字符串或 `{claim, hero_concept, key_evidence, stop_for_paper}` 结构对象，必含 `claim`）。`acceptance_thesis` 声明本课题**以中稿为目的的核心论文主张、目标正文决定性证据与足以收口的边界**（对齐 `docs/TOP_VENUE_WRITING_PLAYBOOK.md`），由 `general.py` 自动透传进每一轮发给 Codex 的 `plan / execution / accept` 的 `input.json` 与 `request.md`，让 Codex 规划、执行与验收全程对齐中稿目标而非无限微调。topic 形如 NV数字-两位或更多序号，direction 是连字符前缀。direction_session 是实际方向会话 ID，owner 是负责该题的稳定执行交接身份，与签发预算的总管分开。experiment_dir 必须是台账所列 experiments 的一个直接子目录。initial_request 说明首个需要判别的问题与停止条件。
- subject 七项为 `idea,hypothesis_id,original_endpoint,target,scope,mechanism,comparator`，idea 等于题号。scope 和 novelty 分别为本题目录 scope.json 和 novelty_audit_log.json 的 ref。scope 原件 id、lane、plan.experiment、brief.science_question 分别与题号、方向、实验目录和原始终点一致。brief.transfer_scope、baseline、mechanism 和 plan.axis 分别包含范围、基线、机制、目标原文。按 03 核同题最新双路查重记录，必须有查询、命中和干净的 OpenReview 归属。只在实际满足准入要求时继续。
- budget 两项 `gpu_hours,cpu_seconds` 为非负数，卡时不超过 plan.cost_cap。任何正预算由所属专项总管在原授权内自动核发，方向窗不可自批。authorization 的 ref 相对于 Q，路径为 `general_authorizations/<题号>.json`。原件 status 为 APPROVED，issued_by 用真实总管地址，source 指向有效授权出处，逐项绑定 topic、direction、direction_session、owner、experiment_dir、subject、budget、scope。总管从方向窗接收这些字段并返回原件位置与摘要，无需用户转贴。零预算可填 null，仅供只读准备。文件本身不能产生权限。
- evidence 是本题目录非空 ref 列表，优先引用精简题卡与证据索引。首轮 independent_review 可为 null，有初审原件时可附 ref，正式确认另核原队列。
- plan-request 用 `{subject,research}`，涉及恢复时附 decision。参见[策略字段](../plans/example-strategy.json)。research 中 response 和 session 分别指向真实 agy JSON 和同目录 session.json，后者含 id、codex（独立于本题方向窗、执行者与逻辑母窗 `hub` 的外审调用标识，如 `agy-cli-independent-review`，严禁填入 `input.binding.hub`/`executor`/`direction` 以满足 `plan_strategy.py` 独立性校验）、at（带时区），conversation_id 与两件一致。常规 case 为 null，expires_at 可为 null，审查最多 90 天且主张变化须重新核适用性。六项 dimensions 为 neighbors、nonlearning、alternatives、mathematics、cost、contribution，各有独立原文 excerpt（至少 24 字符）和非空 sources，前三项必须含回答中实际引用的文献 URL。按[原模板](../plans/strategy-request.md)核主题、触发摘要和唯一结论。
- hold 用 `{signals:[{rule,finding,evidence}],stop_reason:null}`，rule 取 R1 至 R5，evidence 为非空定位字符串列表。正式停止填写真实 stop_reason。换对话先接续原件。方向会话确需变更且无未结批次时，先在原渠道登记接班者。由总管保留上一次原件并在 Q/general_handoffs/<题号>.json 出具交接记录，包含 APPROVED 的 status、topic、owner、from、to、source、issued_by。用 `rebind <题号> --record <ref文件>` 核实，命令所读文件的 JSON 为一个相对 Q 的 ref。不得抹掉原历史。

## Codex 只处理本次 request.md

调研包可附顶层 stage 记录本批真实研究阶段。它与各项执行合同的 probe 或 confirm 不同，不能复制进 strategy。首轮 Gate-0 余量分析写 Stage-0a。subject 草案有调整时用 `strategy <题号> --research <含subject的草案文件>` 取得 agy_binding，再按新指纹核实是否需要独立复评。先履行重大变更和红灯要求。

遵守宿主回执。读请求同目录 input.json 和必要的原证据，优先用内联信息。顶层 `id,verdict,summary,findings,next,artifacts,gpuh` 沿宿主格式，另加顶层对象 **general**。summary 保持一句话。成功用 OK 或 DONE，有实质阻塞用 BLOCKED 并列出缺口。不得用成功状态包装缺件。只读件只回 JSON，不改文件，不发信。执行件按宿主指定隔离目录交付。general 的 role 与请求一致，packet_sha256 原样用正文给出的摘要，核对 input.json。仅增加相应分支的字段。

### plan · Astra High

按[从 Idea 设计实验](scientific_design.md)选本批最重要的问题。用原题和已有实测判断文章还缺哪个决定性观测。在现有清单写出目标现象、竞争解释的不同预测、强对照和结果会改变的决定。已有证据够用时直接复用。模板只示范字段，任务内容按本题设计。

**本地母窗简版。** 仅当本单 `input.json` 带 `planning_route=astra_mother_v1` 时使用。母窗先读本单原件、上轮实收与仍有效的约束。会话历史仅供参考。`general` 返回 `plan`、`strategy`、`execution`，也可按下段只交 `continuation`。宿主绑定本轮身份和材料摘要，控制器根据原件补齐冻结字段。省略下列自动绑定的字段，显式传入冲突值会拒签。摘录缺段时按键补读本单 `input.json`。

- `plan` 只填写 `evidence_gap`、`idea_change`、`stage`、`value`、`independent_feedback`、`opportunities`、`tasks`。程序绑定清单版本、`binding` 全部字段、假设标识、假设与原始终点。
- `strategy` 填 `signals`、`opportunities`，仅当 `input.research` 没有 `decision` 才按原规则给出本轮 `decision`。程序继承身份、调研、既有决策及上批 `closeout`。
- `execution` 沿用下文第 3 项。程序补齐后的清单仍须通过原有 v2 门禁、独立初审与预算核验。

**强对照。** 对 `ready` 且用途为 `mainline`、`alternative` 或 `confirm` 的任务，`control` 须逐字包含 `input.research.subject.comparator`，再分列本批实际运行的对照、未测项和可支持的判断。签发工具会核对原文。若注册要求与本批获准范围无法同时满足，写清冲突，交回复核。引用清单不能代替实际比较。

旧单和逐单委托继续按原请求交完整字段。

**本地自主交接可在规划时结束。** 若已有证据足够，或没有值得继续验证的缺口，用顶层 `verdict=OK`，保留标准回执字段，`general` 仅含 `role=plan`、本轮 `packet_sha256` 和 `continuation`。其中 `decision` 用 `stop`，红灯或重大改向用 `review`，`reason` 指明原证据和判断，`stage` 为 null。此分支不派执行单，不记为新实验或通过验收。正常立项实验继续用下面的完整清单。

参考[规划回包](../general_examples/reply-plan.json)。2026-12-24 起，正式移交的新题 probe 默认明确签 `task_mode=code_edit`，允许实现和隔离区内修复。专门调试或复算可签 `debug`、`script_repro`。只有已核可运行入口、配置和必要资产且仅需执行时才指定 `run_only`。confirm 只能 run_only，须先核锁定的独立初审 PASS。既有签单不追溯扩权。

规划时把可由实现解决的缺项写进同一任务，例如生成日志、校验文件、补齐依赖和按已冻结规则枚举初态。锁定科学端点、强对照、预算和实际止损条件。受管队列的远端超时、独立进程组、适用的 CPU 限制与合理清理余量是预算核验依据。禁止把仅客户端的等待上限当作远端终止。不要附加操作系统级零误差证明或反复要求前一版已解决的形式检查。

1. general 增加 plan、strategy、execution。字段定义见[完整 v2 模板](../plans/example.json)。仅旧格式需自行补齐 `input.binding` 和原始终点，hypothesis 对齐 subject.mechanism，hypothesis_id 对齐 subject。按[研究判断](../plans/research_decisions.md)比较强反方与未决机会。每项任务的 `purpose` 仅限 `mainline|confirm|alternative|countercheck|recheck|correction|auxiliary|writing_evidence`（勿填 `probe`，首轮探索主线用 `mainline`）。任务写明独立分母、对照、同等信息、预算、停止条件和三种判断。只把前置已完成且获准执行的项标为 ready。
2. strategy 用[完整结构](../plans/example-strategy.json)。列全本次机会与信号。仅旧格式自行绑定 code、hub、generation、plan_id，复制 input.research.subject、input.research.research、已有 decision 和 input.prior_closeout。首次无红灯、前置通过才用 decision.state=continue，reason 写依据，gates、review、baseline 为 null。已有恢复 decision 按原件，红灯未解则退回。禁止让近似任务改变分母或清零连续碰壁。
3. execution 是以每个可开工 ready 项 id 为键的对象。每项含 kind（validate 或 branch_run）、stage（probe 或 confirm）、budget（两种资源）和 independent_review。probe 用 null。confirm 要求 confirmation 阶段、confirm 目的、validate 及 `{evidence_version}` 对应实际锁定的独立初审 PASS。写代码只在明确授权的执行模式下进行，科学裁决留给母窗。

### execution · Astra High

新签发的执行单统一使用 `gpt-6.3-astra` high，覆盖 `code_edit`、`debug`、`script_repro` 和 `run_only`。任务模式仍限制实际操作范围。执行与验收分开，独立验收者只读。已签旧单沿原键和原模型办结。

参考[执行回包](../general_examples/reply-execution.json)。开工记录只通过本单 start 完成。不得改状态文件或重建 token。

**关机接续。** 首次开工只登记一次。恢复时复用原凭据、原目录和已有产物。已提交的任务按原 ID 收果、核账、交回执。

**新单用卡。** 在原执行端用 [general_gpu_resume.py](../general_gpu_resume.py) 的 `submit-once`，后接原 `gpu_queue.py submit` 的参数。队列侧传 `--lane gpt`、题号、阶段、预算和资源参数，分隔符 `--` 后用 `--task` 传完整请求键。沿用原预检和远端时限。用 `status` 查询，`wait` 等待。失败和取消也保留原 ID。

**依赖。** 先核远端环境和缓存。缺少的大包优先在任务隔离目录按锁定版本安装。传输中断后复用已校验的分块。

**长训练。** 把 [training_checkpoint.py](../training_checkpoint.py) 随脚本上传。按[续训示例](training_checkpoint.md)由远端父入口调用 `supervise_training`，训练子进程调用 `run_training`。每个训练臂和种子独立存档。远端仍在运行时只接回原作业。可回放的训练意外退出后，从最后完整存档自动接续一次，沿用原截止和剩余额度。

**工程问题就地解决。** 优先在同一次 `start` 后完成实现、自检、修复与回归。按原输入与判据修正可复现的工程故障，验证修复后再进入下一步。已经提交的作业按原任务 ID 收取，不因重连、超时或切换母窗重投。遇到共享工具失效，保留最小复现、失败阶段、原始命令和已核实的资源状态，集中交维护方处理。 获签实现项可在原隔离目录内自行创建或修复入口、路径、编码、序列化、计时记录、环境依赖和测试，优先复用已有兼容环境。按冻结协议生成清单，不能另选种子、缩减分母、调换留出、改基线或降低成功门槛。对可修复问题一次列全、修复和回归，不因单个非科学缺陷要求外部重签。保留新增文件与摘要给下一步，禁止覆盖注册原件、旧证据或原 results。

Windows 本地合并相邻读取，显式使用 UTF-8。避免并发拉起多份安装或沙箱初始化，耗时步骤留进度和退出状态。不要在只等远端作业时重复安装或发单。写入后失联、付费状态不明、真实协议冲突或预算不足须停止相关动作并保留现场。已发生的耗时和费用如实记账。技术未运行不构成对科学假设的否决，也不自动授权第二次付费。

首次开工用宿主的 attempt_id 调用 start。仅在获准 workdir 按计划执行，遵守预检、同卡同精度、强基线与独立留出。general 增加 token、outcome（completed、not_run 或 infrastructure）、artifacts（工作目录或本次尝试内非空原件 ref 列表）、cpu_seconds、findings（非空定位字符串列表）。顶层 gpuh 填实耗，未知不能填零。基础设施问题和实验结果分列。

### accept · Astra High

对照[规划时的预测](scientific_design.md)独立判断。分别说清哪种解释得到支持、真实终点和代价怎样变化、文章主张能成立到哪里。负结果和未决都是有效科学交付。区分工程未跑、载体缺乏分辨力、方法失效与原问题被反驳。

仅当正式请求明确为本地自主交接时，在 `general` 内另附 `continuation`。保留逐单旧回执的原字段集。按真实结果填写下列三项。

| 字段 | 填写规则 |
|---|---|
| `decision` | 有具体证据支持可继续改善且授权充足时用 `continue`。达到收口边界或明确止损用 `stop`。红灯、重大改向、授权或外部实质阻塞用 `review`。 |
| `reason` | 用原始终点、代价和反例说明判断。续批时明确仍开放的机会与最小验证。技术未跑时写清已修复的缺陷、复用原件和未测部分。 |
| `stage` | 保持阶段填 `null`。只有前阶段已完成验收且获准跨阶段时，才在 `continue` 下写下一阶段。 |

核对 `acceptance.opportunities` 中的开放机会和 `closeout` 一致。未运行不得编造研究版本。技术修复仍受原授权、队列查重和费用约束。不得将 `baseline_once` 的真实科学判别解释为可以无限续跑。终态由宿主写入原题目录，验收模型不发信。

参考[验收回包](../general_examples/reply-accept.json)。核本轮真实产物与消耗，再据原始终点裁决。

general 增加 acceptance、closeout。前者仅交[验收模板](../plans/example-acceptance.json)的 evidence、opportunities、paths（opportunities 默认仅填本轮新发现机会，无新机会填 `[]`；若原样复述已有机会须严格保持 `claim/potential/state/review` 不变）。后者仅交[三维结案](../plans/example-strategy-closeout.json)的 dimensions、versions、reviews、resources、goal_shift、evidence。其余绑定由本地主控从已签单据补齐。核独立分母、区间、最坏切片、成本、反例及未测项，按研究版本与阶段记账。技术失败不得记为研究净胜或失败。若本批次某研究路径实际未运行（outcome=not_run），acceptance.paths 中对应路径的 impact 必须填写 `not_run`（严禁填 `unchanged`，否则被 `general.py:980` 拦截），且纯核账未运行批次可直接返回 `verdict=OK/DONE` 结案。新红灯先报阻断，未开工项仅在确需关闭且从未发件时由方向窗使用 acceptance-request 的 --close-unstarted。
