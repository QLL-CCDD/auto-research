# 审计档案（Audit Records）

## 2026-12-16 · [BENCH-04 交接勘误与归档复核](2026-12-16_bench04_status.md)

交接快照的 L3 行已过时。合并题维持停止投入，不再派工。[离线完整审核 HTML](2026-12-16_bench04_full_review.html) 收录结果卡、历史复审、复算脚本和日志，数据文件指向固定版本。

## 2026-12-15 · BENCH-01 ⊕ BENCH-04 最终收口

[结果卡、止损逐项裁决和复算](2026-12-15_bench04_closeout/README.md) · [复审 #6 的原始快照](2026-12-15_bench04_reaudit/README.md)。旧返工单只供追溯，Position 名额已释放。

永久保存的独立审计记录。新的审计按 `YYYY-MM-DD_<主题>` 命名追加，不要改写旧记录。

## 2026-12-15 · BENCH-01 ⊕ 04 返工版三路复审

审计对象为 `5ca6a6f`。[综合分析与取舍](2026-12-15_bench04_reaudit/README.md)对照上一轮两项阻断问题，记录新反例、审稿分歧及继续投入的条件。原认证方案维持 `NO_GO`，建议在已有止损日期内只验证按用途分开决策的主张。

后续课题可直接使用[立项、扩实验与定稿检查单](2026-12-15_bench04_reaudit/checklist.md)、[误拒风险检查器](2026-12-15_bench04_reaudit/risk_check.py)和[复核输出](2026-12-15_bench04_reaudit/results.txt)。

## 2026-12-14 · `BENCH-01 ⊕ BENCH-04` ICML 2027 Position 封版稿双路独立审计

两路审计互不共享上下文，都基于 `main@26b100d` 只读进行，封版提交为 `65bb5f2`/`fed3078`。两路先完成盲评，之后才对照原红队签字与 P-Accept 报告；成稿后经书面往来对齐，分歧都通过实跑复核解决。

| 文件 | 内容 |
|---|---|
| [`2026-12-14_bench04_position_dual_independent_audit.md`](2026-12-14_bench04_position_dual_independent_audit.md) | 合并报告：裁决 `NO_GO` / Borderline Reject，缺陷 P0=2 / P1=11 / P2=8，附 Top-3 修改处方 |
| [`2026-12-14_bench04_rework_tasklist_and_stoploss.md`](2026-12-14_bench04_rework_tasklist_and_stoploss.md) | 可直接分派的 21 项返工任务单（精确到文件/行号/验收断言）与 `12-21`、`01-08` 两道硬止损节点 |
| [`2026-12-14_bench04_dual_audit_trail/`](2026-12-14_bench04_dual_audit_trail/) | 两路完整分析记录（A/B 首轮盲审报告与评分原文、时间线日志与首轮误判复盘、74 篇引文核验与 37 面板双样本存活评估、4 篇原论文官方 `.tex` 逐行引文核验、5 封跨机对账信件全集、管线漏洞根因分析） |
| [`2026-12-14_bench04_audit_sims/`](2026-12-14_bench04_audit_sims/) | 11 个 0-GPU 复现脚本、图 3a 图例遮挡截图，以及 `outputs/` 下全部 12 份完整 `.txt` 原始输出 |

**两项 P0**：
1. forward oracle null 忽略了有限代理方差，第一类错误率失控。完美孪生代理被误判的比例为 15–42%，名义值是 2.5%。
2. WorldEval 面板审计的是原文已声明不适用于复杂任务的 FID，不是它的主评测器。

**处置建议与管线落地**：封版稿建议退回 `L3_REWORK`（台账状态由作者本人更新）；针对本次暴露的流程盲区，已在 [`../RED_TEAM_AUDIT_GATES.md`](../RED_TEAM_AUDIT_GATES.md) 新增 `G37–G41` 门禁，更新 [`../NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md`](../NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md) §2.2 第 7 条为双侧有限样本正对照，并直接修复 `scripts/audit_preflight.py`（PyMuPDF 优先 + `pdftotext` 双栏兼容与显式跳过告警 + `G41` `\times\text{--}` 检测）与 `scripts/lint_repo_hygiene.py`（封版文本哈希 CRLF/LF 跨平台兼容）。

## 2026-12-13 · ICML 2027 六篇候选双路独立红队审计

两路审计互不共享上下文，都基于 commit `2a261e5` 只读完成，审计者不得阅读仓库内的自评文档。

| 文件 | 内容 |
|---|---|
| [`2026-12-13_icml2027_red_team_report.md`](2026-12-13_icml2027_red_team_report.md) | 审计 A：总评排序、逐篇 Top3 致命点、组合风险、L1 储备评估、G1–G17 |
| [`2026-12-13_icml2027_red_team_report_b.md`](2026-12-13_icml2027_red_team_report_b.md) | 审计 B：逐篇法医报告（含 120 DPI 视觉巡检）与交叉校准表 |
| [`2026-12-13_icml2027_cross_analysis.md`](2026-12-13_icml2027_cross_analysis.md) | A × B 交叉分析：共识硬伤、互补撞车文献、分歧裁决、修正后的组合 |
| [`2026-12-13_icml2027_raw_A/`](2026-12-13_icml2027_raw_A/) | 审计 A 的 7 份子审计原文（6 篇各一份 + L1 储备池） |

**处置结果**：`VLA-06` / `VLA-02` / `CA-01` 红队撤稿（FALS-32/33/34）；`W2-07` 与 `BENCH-01`⊕`BENCH-04` 转 L3_REWORK；流程级教训 FALS-35。规范落地见 [`../PLAYBOOK.md §14`](../PLAYBOOK.md)、[`../RED_TEAM_AUDIT_GATES.md`](../RED_TEAM_AUDIT_GATES.md)、[`../NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md`](../NOVELTY_COLLISION_AND_ANTI_MIRAGE_PROTOCOL.md)。

> 注：审计 A 报告中的 arXiv 号均来自联网检索；主审二次确认过的包括 2609.34599、2610.37196、2610.30735。其余引用前请再核对一次。

---

## 2026-12-13 · `BENCH-05 (Phylogenetic Collapse)` 外部双路独立盲审与 0-GPU 合成负对照（PR #1 & PR #2）

针对已按 `FALS-28` 止损冻结的 `BENCH-05` 审稿包（`Report-Transit@1ca3148`），归档由外部协作者 `@lijin686686` 提交的两份独立法医审查与可复现 0-GPU 合成负对照模拟：

| 文件 | 来源 | 内容与核心证伪结论 |
|---|---|---|
| [`../../experiments/bench05_phylogenetic_collapse/external_audit_2026-12-13/INDEPENDENT_AUDIT_REPORT.md`](../../experiments/bench05_phylogenetic_collapse/external_audit_2026-12-13/INDEPENDENT_AUDIT_REPORT.md) + [`audit_sims/`](../../experiments/bench05_phylogenetic_collapse/external_audit_2026-12-13/audit_sims/) | PR #1 | 六维盲审（3/10 Reject）+ `sim_audit.py` / `sim_c2.py`：Sim A 证明零克隆严格 Rasch 下 Balanced Core 协议仍判 Oracle $p\approx 0$ 假胜（量尺未链接 + 参考集 $\subset$ 训练池）；Sim D 证明 $\rho=0$ 丢平局即可造出 $\kappa=1.29$；指出原始/残差/潜效用相关混用与 Theorem 3 撞车 `arXiv:2610.19095` Prop.1 |
| [`../manuscripts/bench05_icml2027_independent_review_2026-12-13.md`](../manuscripts/bench05_icml2027_independent_review_2026-12-13.md) | PR #2 | 投稿前法医预审（2/10 Reject）：补充现象撞车 `arXiv:2602.24086`（NeurIPS'26）与 GWAS 逆平方相关权先例（Chen & Liu 2011）、2PL 截距重构错误、完整矩阵 1PL 模型序代数不变性、`other` 64 模型混同单家族（占同族正例对 42.9%）、Arena 二层嵌套 CV 全局 `oof_diff` 泄漏、$12\times 800$ 矩阵多不动点严格代数反例及跨表方法身份拼贴 |

**沉淀门禁**：提炼为 [`../RED_TEAM_AUDIT_GATES.md`](../RED_TEAM_AUDIT_GATES.md) **`G27–G30`** 与 [`../FALSIFICATION_LESSONS.md`](../FALSIFICATION_LESSONS.md) `FALS-28` 深度复盘档案。

---

## 2026-12-13 · VLA 与 🌀 噪声/流场 35 项外部独立法医审计（两路合并版，commit `f919b0b`）

0-GPU 只读。两路互不共享过程的独立审计（审计 1 主笔：主审 + 12 路分区审计员；审计 2：独立会话），只认 `.py` 源码与原始 JSON，逐题复算、剥壳四类查重、四档终裁；两路成稿后逐条对照，分歧经书面往来达成一致。

| 文件 | 内容 |
|---|---|
| [`2026-12-13_external_vla_noise_forensic_audit.md`](2026-12-13_external_vla_noise_forensic_audit.md) | 《冷水四问总评表》、两路对照与合并裁决、35 项四档终裁总表、梯队 A/B 7 篇法医解剖单（含主审复算附注与审计 2 补充）、梯队 C/D 核验单、arXiv API 核验与修订建议 |
| [`2026-12-13_external_vla_noise_forensic_audit.json`](2026-12-13_external_vla_noise_forensic_audit.json) | 机读摘要（35 项逐题复算值、源码行号、撞车文献、合并裁决、187 个 arXiv 编号核验结果） |

**结论**：有实证支撑的 `KEEP_MAIN` 0 项；`W2-14` 有条件 `KEEP_MAIN`（0 代码 0 数据）；`W2-07` 合并裁定为 `SALVAGE_TO_ROBOTICS`（新漏检撞车 `2611.26627`；升回 KEEP 的三条硬条件见报告 §〇·二）；`MISKILLED_BY_BUG` 0 项；其余 33 项 `CONFIRMED_DEAD`。两路一致建议：`FALS-31`「单卡全参必崩」降为未证实（`W2-12 P105` 带 G20 `.mean()` Bug），未改动原文。
