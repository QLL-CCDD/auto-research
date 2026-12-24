# 换窗、通信故障与审查者失联

**2026-12-24 新题先判定执行权。** 若题内已有 `codex_handoff.json`，先核 `G status`、当前请求、原宿主作业、开工证据和 `codex_result.json`。本地接续期间不需要每项都有信箱回执。原方向窗只核交接和终态，不得以没有批内邮件、方向窗换代、等待超时为由启动另一条执行路径。运行中、已开工、可能写入或计费未知均不得重派。下文逐单收信与只读接替流程适用于原来逐单投递的未结工作。

适用于以后启动的研究对话。总管有权在既有职责与授权内处理正常的接班、独立复核，并在实验仍能说明科学现象或补齐 ICML 核心证据时通过不可变追加式原件（`Q/general_budget_amendments/<题号>/<名>.json` + `G amend-budget <题号> --record <原件>`，超原 `scope.plan.cost_cap` 须同步附获批 `scope_cost_cap_amendment`）按批追加预算，无须用户转贴提示词；执行端严禁自行扩额。重大改向、解冻红灯/停令或超出既有授权范围仍由用户裁决。M、Q、G 的定义见[启动流程](launch.md)。

## 新题的恢复判断

**Windows 重启后。** 原账号登录后，原 Bridge 和 GPU 调度器自动接续。睡眠唤醒时保留仍活跃的进程。宿主按题号、请求、尝试、进程和系统启动记录判断接续位置。工作区仍使用原目录。

| 中断位置 | 原宿主的动作 |
|---|---|
| 规划或验收 | 规划接回该题母窗。验收保持独立只读。 |
| 本地准备 | 核开工记录、凭据和原队列，沿用已有代码、数据及准备进度。 |
| 正在提交 | 对照 `gpu-submission.json` 与原队列，按原请求键取回唯一队列 ID。 |
| 远端排队或运行 | 保留作业，等原 ID 收果。远端仍在运行时无需加载训练存档。 |
| 原作业结束 | 按原产物核账、交回执、独立验收。 |
| 证据不齐 | `recovery_pending` 保留原额度，原宿主后续核对。其它题照常推进。 |

从 `gpt_bridge.log` 查接续事件，从 `gpt_bridge_state.json` 的 `by_request_key` 查原键。确认远端进度要核实际作业 ID 和预约。训练进程自身中断时按[训练存档](training_checkpoint.md)恢复。已交回的题沿用原方向的决定。

**规划母窗。** 本地新单以题号对应一个只读 Astra High 规划线程。原宿主用 `gpt_bridge_threads.json` 的 `mothers` 记录题号、线程和前代。续用前核实同题原键和实收，执行或验收线程不能登记为母窗。母窗与方向窗的代次分别管理。临时故障先保留原键，不能因收信超时、侧栏未显示或方向窗换代就创建第二个研究入口。母窗无法继续时，按现有原件恢复，保留旧 ID、原因与最近实收。切换不会重发已开工的单。

**工程故障。** 在获准的隔离区、原尝试、原预算和协议内，执行端自行修复。复用已确认的预检与依赖，避免重复下载。未启动模型的临时故障先按原键核实。已开工、远端是否运行不清或费用未知时只对账。正式作业、科学判断和审批仍按原证据分别核验。

先看题内 `state.json` 的请求键、`bridge_status`（用 `G status` 查询）以及 `bridge/<请求键>/attempts/<尝试号>/progress.json`。进度文件是诊断信息。开工以 `start.json`、原宿主同一尝试和队列为准。执行者的“正在等待”、程序退出码和终态通知各自不能证明已有科学数据。

| 情况 | 处理 |
|---|---|
| 已有移交但尚未排入本地执行 | 查原 Bridge 心跳、写任务并发和截止时间。旧版逐单 `dispatch` 不能用作加速入口。 |
| 进度为 `no_progress` 或 `waiting_after_start` | 查最后成功返回的命令或文件变更、依赖准备和远端作业。只看到重复等待时不算恢复。不要同时开第二份命令、沙箱或桌面。 |
| 已有 `start.json`、本地写入或未结 GPU 费用 | 保留现场，按原请求和队列记录核账。不能因 CLI 超时假定零费用或重新提交。 |
| 方向窗换代 | 由原总管出具同一题、原会话与实际接班会话对应的换绑凭据，按合同走 `G rebind`。换窗不重开实验。 |
| 已见 `codex_result.json` | 核对终态原因、实际验收、未结项和用量。以 `codex_result_delivery.json` 和方向窗实际收件分别确认投递、签收。已交回不得再启动同一交接。 |

### 旧单先看真实结果

总管在建窗前把稳定键放在标题开头并传给方向窗。方向窗登记回报须带该键、所属总管、当前真实会话及项目 ID。若建窗后返回超时，由总管在原项目核同键意向、会话、登记和回信。唯一匹配时将原件位置及核对结论另记索引，沿原会话继续。仅标题相同、列表为空、多个匹配或归属不明时，保留待核，不重发。无需用户转贴。

有待处理来信或已到期先处理。否则用原 ar_mail wait 阻塞到最近一项待办截止，无明确截止使用原默认时长。超时返回码 3 只触发一次原键核对。按下表处理到期项，标明下一次恢复所需事件，继续其他工作。没有可行动的新证据时不重复检查同一过期项。只剩待收事件再回原信箱等待。

| 看到的情况 | 唯一下一动作 |
|---|---|
| 创建时没有可用模型或服务环境 | 保持现有项目，在原总管中核角色配置与权限。未创建前可以修复原输入。 |
| 已有 intent，创建结果不清 | 查同一项目原会话、同一键的回执及登记。不能删除意向、换键重建或并派。 |
| 有会话 ID，首回合未运行 | 对照 nv_lanes 登记和原信箱。只在确认原会话停止、未派单时续原 ID。桌面和 CLI 会话须分别核实。 |
| 来信先于宿主状态完整落盘 | 原请求键保留，等宿主确认后再签收。没有真实回执不得凭信件或文件名签发。 |
| 宿主明确拒件 | 按 [reconcile 条件](launch.md)办。已开工、成本不明或可能在跑的执行单只查账，绝不套用只读接替。 |
| 只读规划或验收确实失联 | 执行下节。原单过期本身不构成授权。 |
| 其它课题仍有工作 | 将本题待审原因、原键、截止、职责和下次检查条件记入索引。处理其余已获准工作。只剩等待时沿原信箱阻塞，不新建监听。 |

### 正式新题 · Astra 只读任务

方向窗在 status 发现规划或验收缺件时，先核原宿主、原尝试、信箱、截止时间及真实进程。已有可用原回执则按原键办理。原宿主状态不明先对账。**仍在运行、执行类、冻结及无法确认费用的任务不得改派。**

1. 确认失联后，方向窗将证据交所属总管。总管在既有权限内核实并在 Q/general_recoveries/<题号>/<原键>.json 给出本次决定。原件包含 status=APPROVED、issued_by（实际总管地址或 controller）、topic、request、role（plan 或 accept）、generation、request_sha256、direction_session、source（授权出处）和 unavailable（失联证据）。不得由方向窗自签。若原 Stage-0a 唯一分析已占额，只有总管明确批准替换同一材料的失联分析时才可附 override_analyze_cap=true。不能用于增加研究分析或重复成功任务。
2. 方向窗用仅含相对 Q 的 path 和原件 sha256 的引用文件执行 `G recover-readonly <题号> --request <原键> --record <引用文件> --due <带时区的新截止>`。此命令生成关系明确的替换单，保留原材料、原代次、已用额度、执行实物与原记录。没有输出新键时先排查，绝不重建题目。
3. 只对新键执行一次 `G dispatch <题号> --request <新键>`，然后沿原信箱阻塞收件。原单晚到保持分列，不能代替新回执。若结论冲突，先冻结相关签发，核实差异再决定。验收接替不重做实验。另一评审也失联时不递归扩派，转总管核基础设施与已有证据。

### 新登记的核心双审 · 独立接替

本段仅适用于 core_review/review.py 新登记且记录 recovery_policy=independent_replacement 的双审。不得篡改已登记旧案的策略。双审与普通只读规划使用不同命令。

- 在同案核原指定人真实不可达，留有时间的证据，并确认另一方已独立交稿。当前 HUB 在原权限内指派与执行方、另一审查人和协调者分离的空白会话。新审查者必须先盲读，不能“替原人签字”。
- 用 `review.py recover CASE APPROVAL.json`。批准内容为 status=APPROVED、case、request、case_sha256、side、from、replacement、fresh_context=true、issued_by、generation、source、availability。最后一项是仓库相对原件引用，原件含 case、reviewer、status=unreachable、checked_at、detail。
- 只给新审查者原始 blind 与 manifest。用 `review.py recovery-record CASE REPORT.json` 记 blind 阶段。再用 `review.py recovery-compare CASE` 取得封存的双方意见，分别阅读对方意见并用 recovery-record 记录 replacement 和 counterpart 两份回应。报告含 case、request、phase、reviewer、turn、manifest_sha256、blind_sha256、against_sha256、text、blind_confirmed、source。盲读阶段 against_sha256 为空，blind_confirmed 为 true。其它阶段绑定对方首稿摘要。source 指向实收的 conversation_id、turn_id、status、response、at 原件，不允许推测或补造 ID。
- `review.py recovery-close CASE DECISION.json` 由现任 HUB 记录 case、request、owner、generation、files、text。files 绑定 recovery.json 和三份报告的实际摘要。原件晚到或发生漂移保持待核。讨论完成没有签发效力，仍核调研、红灯、授权和预算。

### CPL 保留边界

原 CPL v709 缺反向回应，保留原身份和未结状态，停止追派。v710 迁移验收按原始摘要与历次实际交接链读取，不改原件或代签。CPL 为储备问题，停令优先，不因诊断读取成功而安排任何新实验。
