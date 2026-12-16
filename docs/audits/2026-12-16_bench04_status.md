# BENCH-01 ⊕ BENCH-04 归档复核与交接勘误

[12 月 16 日交接快照](2026-12-16_window_cutover_snapshot.md) §2 中 BENCH-04 的 `L3_REWORK` 行误用了旧状态。请勿据此派工。保留原始交接记录以供追溯。

在 `main@c9dbeab` 复核 [PR #11](https://github.com/QLL-CCDD/auto-research/pull/11) 后的状态，BENCH-01 为 `L0_MERGED / MERGED_INTO_BENCH04`，BENCH-04 为 `L0_STOPPED`。ICML 2027 Position 占用 0/1。自被审版本以来 BENCH-04 目录仅新增 STOP_NOTE.md。没有新实验、改题确认集或重启授权。

- [完整结果卡与复现命令](2026-12-15_bench04_closeout/README.md) · [原复审脚本与日志](2026-12-15_bench04_reaudit/README.md) · [原止损门槛](2026-12-14_bench04_rework_tasklist_and_stoploss.md)
- [双峰](2026-12-15_bench04_closeout/replay.txt)及[预算匹配的等率控制](2026-12-15_bench04_closeout/budget.txt)已否决此版本的普遍误拒上限。[分组与功效](2026-12-15_bench04_closeout/summary.txt)不足以支持现实替代承诺。用途分离只保留为探索性观察。
- 可汇报为评测质量控制案例，本题不申请新增 GPU 或 token。停止投入，未过 G20，不登记新 FALS。本勘误不变更台账、稿件或队列。

在上述提交的仓库根目录复核

```sh
python scripts/ledger_cli.py status --id BENCH-01
python scripts/ledger_cli.py status --id BENCH-04
git diff --name-status 5ca6a6f c9dbeab -- experiments/bench04_wm_evaluator_audit
```
