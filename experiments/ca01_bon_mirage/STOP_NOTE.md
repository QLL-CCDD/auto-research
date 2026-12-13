> **[SAC 审计状态声明 · 2026-12-13 红队撤稿 · FALS-34]** `CA-01` 已撤出 ICML 2027，状态 `L0_STOPPED / RED_TEAM_KILLED`。本目录代码与结果保留为历史记录，**禁止再据此稿件宣称任何结论**。

# STOP_NOTE — CA-01（FALS-34）

撤稿依据：2026-12-13 两路独立红队审计（互不共享上下文）的共识结论。详见
- [`docs/audits/2026-12-13_icml2027_red_team_report.md`](../../docs/audits/2026-12-13_icml2027_red_team_report.md)（审计 A）
- [`docs/audits/2026-12-13_icml2027_red_team_report_b.md`](../../docs/audits/2026-12-13_icml2027_red_team_report_b.md)（审计 B）
- [`docs/audits/2026-12-13_icml2027_cross_analysis.md`](../../docs/audits/2026-12-13_icml2027_cross_analysis.md)（交叉分析）
- [`docs/FALSIFICATION_LESSONS.md`](../../docs/FALSIFICATION_LESSONS.md) `FALS-34`

## 致命问题（两路审计均已复核）

- **撞车**：`arXiv:2610.37196`（How Much Can Best-of-N Help a World Action Model?：bitwise 可复现分支 + CRN + 每候选 17 次重复续演 + fail-gated selector）未引用。
- **思想来源未致谢**：`theory_proofs.md:L3` 与本目录 `references.bib:L9` 记载课题源自 ICLR 2027 Sub #51955 Reviewer 3bcr；投稿稿删除该出处并把该在审稿列为批判靶子。
- **挑样**：`run_0gpu_tts_protocol_audit.py:L230-239` 按 `(-mixed_sft, -flips)` 选 16 任务（富集约 6.4×），正文却称 pre-registered / non-cherry-picked。
- **配置失实与未完稿**：正文 T=100，`p99_*.json` `max_steps=200`；PDF 残留 LIBERO 占位段、Table 4 PureZ0 整列 `--`；8 篇协议审计表 4–5 项归类失实；t*=20“相变”为正负抵消、Det-1 补救 p=0.45。
- **作业处置**：P106（LIBERO-10 resume）于 2026-12-13 17:16 CST 在 l40s 按用户指令终止（rc=-15），P107（SmolVLA）已从队列取消；终止时的部分结果存档为 `results/p104_ca01_libero10_pi05_PARTIAL_at_kill_20261213.json`。

## 如需复活

从零走 [`docs/PLAYBOOK.md §14`](../../docs/PLAYBOOK.md)（v4.0）全部门禁：先做双路撞车检索并正面界定上述撞车文献，再修正所有论文 ≠ 代码的问题，重新跑独立样本。
