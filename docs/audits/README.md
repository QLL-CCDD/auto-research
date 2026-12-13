# 审计档案（Audit Records）

永久保存的独立审计记录。新的审计按 `YYYY-MM-DD_<主题>` 命名追加，不要改写旧记录。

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
