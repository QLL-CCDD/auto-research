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

---

## 2026-12-13 · `BENCH-05 (Phylogenetic Collapse)` 外部双路独立盲审与 0-GPU 合成负对照（PR #1 & PR #2）

针对已按 `FALS-28` 止损冻结的 `BENCH-05` 审稿包（`Report-Transit@1ca3148`），归档由外部协作者 `@lijin686686` 提交的两份独立法医审查与可复现 0-GPU 合成负对照模拟：

| 文件 | 来源 | 内容与核心证伪结论 |
|---|---|---|
| [`../../experiments/bench05_phylogenetic_collapse/external_audit_2026-12-13/INDEPENDENT_AUDIT_REPORT.md`](../../experiments/bench05_phylogenetic_collapse/external_audit_2026-12-13/INDEPENDENT_AUDIT_REPORT.md) + [`audit_sims/`](../../experiments/bench05_phylogenetic_collapse/external_audit_2026-12-13/audit_sims/) | PR #1 | 六维盲审（3/10 Reject）+ `sim_audit.py` / `sim_c2.py`：Sim A 证明零克隆严格 Rasch 下 Balanced Core 协议仍判 Oracle $p\approx 0$ 假胜（量尺未链接 + 参考集 $\subset$ 训练池）；Sim D 证明 $\rho=0$ 丢平局即可造出 $\kappa=1.29$；指出原始/残差/潜效用相关混用与 Theorem 3 撞车 `arXiv:2610.19095` Prop.1 |
| [`../manuscripts/bench05_icml2027_independent_review_2026-12-13.md`](../manuscripts/bench05_icml2027_independent_review_2026-12-13.md) | PR #2 | 投稿前法医预审（2/10 Reject）：补充现象撞车 `arXiv:2602.24086`（NeurIPS'26）与 GWAS 逆平方相关权先例（Chen & Liu 2011）、2PL 截距重构错误、完整矩阵 1PL 模型序代数不变性、`other` 64 模型混同单家族（占同族正例对 42.9%）、Arena 二层嵌套 CV 全局 `oof_diff` 泄漏、$12\times 800$ 矩阵多不动点严格代数反例及跨表方法身份拼贴 |

**沉淀门禁**：提炼为 [`../RED_TEAM_AUDIT_GATES.md`](../RED_TEAM_AUDIT_GATES.md) **`G27–G30`** 与 [`../FALSIFICATION_LESSONS.md`](../FALSIFICATION_LESSONS.md) `FALS-28` 深度复盘档案。
