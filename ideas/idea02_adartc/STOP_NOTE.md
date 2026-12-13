> **[SAC 审计状态声明 · 2026-12-13 红队撤稿 · FALS-33]** `VLA-02` 已撤出 ICML 2027，状态 `L0_STOPPED / RED_TEAM_KILLED`。本目录代码与结果保留为历史记录，**禁止再据此稿件宣称任何结论**。

# STOP_NOTE — VLA-02（FALS-33）

撤稿依据：2026-12-13 两路独立红队审计（互不共享上下文）的共识结论。详见
- [`docs/audits/2026-12-13_icml2027_red_team_report.md`](../../docs/audits/2026-12-13_icml2027_red_team_report.md)（审计 A）
- [`docs/audits/2026-12-13_icml2027_red_team_report_b.md`](../../docs/audits/2026-12-13_icml2027_red_team_report_b.md)（审计 B）
- [`docs/audits/2026-12-13_icml2027_cross_analysis.md`](../../docs/audits/2026-12-13_icml2027_cross_analysis.md)（交叉分析）
- [`docs/FALSIFICATION_LESSONS.md`](../../docs/FALSIFICATION_LESSONS.md) `FALS-33`

## 致命问题（两路审计均已复核）

- **论文 ≠ 代码**：Eq.5 Ada-Blend 常数（0.35/0.12）来自废弃分支 `ada_rtc_v2`（`eval_async_rtc.py:L840-848`），实跑为 3-chunk TE + 余弦渐入；`Id-Jac` 宣称零反向图，实跑 `vjp_steps=1`；Spatial 步数上限写 220、实跑 280（按 220 截断主结果 83.3%→73.3%）；SmolVLA `s_max` 写 14 实为 10；追踪器写 p75 实为 p90；Eq.4 线性实为余弦；5-call 开销探针从未实现（probe JSON 无 t0/t1/ρ1）。
- **基线不公平**：PI-RTC 软掩码在 20Hz 被 `eff_h=d+1` 截成 1 步、用更保守的 p90；L40S 主表移除了在 5090 上多处胜过 Ada-Blend 的 TE；`main.tex:L379` 跨 5090/L40S 比较。
- **撞车**：FreeBar `2610.14997`、VLASH `2512.01031`、FASTER `2603.19199`、`2612.10747`、AAC `2604.04161` 未引用。
- **与 VLA-06 逻辑冲突**：1–2 步流推理即可大幅降延迟，削弱“10 步 VJP 延迟悬崖”的动机。

## 如需复活

从零走 [`docs/PLAYBOOK.md §14`](../../docs/PLAYBOOK.md)（v4.0）全部门禁：先做双路撞车检索并正面界定上述撞车文献，再修正所有论文 ≠ 代码的问题，重新跑独立样本。
