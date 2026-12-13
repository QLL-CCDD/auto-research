> **[SAC 审计状态声明 · 2026-12-13 红队撤稿 · FALS-32]** `VLA-06` 已撤出 ICML 2027，状态 `L0_STOPPED / RED_TEAM_KILLED`。本目录代码与结果保留为历史记录，**禁止再据此稿件宣称任何结论**。

# STOP_NOTE — VLA-06（FALS-32）

撤稿依据：2026-12-13 两路独立红队审计（互不共享上下文）的共识结论。详见
- [`docs/audits/2026-12-13_icml2027_red_team_report.md`](../../docs/audits/2026-12-13_icml2027_red_team_report.md)（审计 A）
- [`docs/audits/2026-12-13_icml2027_red_team_report_b.md`](../../docs/audits/2026-12-13_icml2027_red_team_report_b.md)（审计 B）
- [`docs/audits/2026-12-13_icml2027_cross_analysis.md`](../../docs/audits/2026-12-13_icml2027_cross_analysis.md)（交叉分析）
- [`docs/FALSIFICATION_LESSONS.md`](../../docs/FALSIFICATION_LESSONS.md) `FALS-32`

## 致命问题（两路审计均已复核）

- **撞车**：`arXiv:2610.30735`（When One Step Is Enough：6 个 VLA 0.45B–4.7B + 4 仿真基准 + 真机，单步 Euler 基本不输多步）、`2606.05737`（One-Step Action Generation for VLA）、`2604.05656`（SnapFlow，同在 π0.5+SmolVLA+LIBERO）、`2605.00941`（Flow Matching 单步后验协方差闭式恒等式），均未引用。
- **样本伪独立**：`l40s_kstep_tweedie_discovery.py:L241` `inits[ep % len(inits)]` + `n_trials=3` → “3-seed”每任务只测前 3/50 初始态；确定性 `K1_zero` 换 seed 成败翻转（libero_10 7/30、4/30），环境随机性未锁。
- **主张被自身数据反证**：π0.5 上无一项 p<0.05；π0.5 LIBERO-10 上被称为“原点 OOD 陷阱”的 `K1_zero` 反为最高（83/90=92.2%）。
- **虚假陈述**：`main.tex:L492` 称 Table 7 报告 cluster CI，表中无 CI 列；摘要 `p≤3.4e-4` 实为 4.45e-4。
- **方法卖点未验证**：Adaptive-K 只在 2D 玩具（障碍半径作为网络输入、探针与分岔轴对齐）上运行过。

## 如需复活

从零走 [`docs/PLAYBOOK.md §14`](../../docs/PLAYBOOK.md)（v4.0）全部门禁：先做双路撞车检索并正面界定上述撞车文献，再修正所有论文 ≠ 代码的问题，重新跑独立样本。
