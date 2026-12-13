> ⛔ **[SAC 审计状态声明 (L0 / FALS-28)]** 本目录是 BENCH-05 外部独立审计的合成对照脚本，仅用于证伪与复核，不是正面实验结果。

# 审计用合成对照

拟合函数（`fit_1pl_irt_weighted`、`residual_corr`、`iter_r2_kish_weights`）从被审脚本原样复制，数据全部是合成的，不依赖任何真实响应矩阵。随机种子固定，输出可逐字复现。

| 文件 | 内容 |
|---|---|
| `sim_audit.py` | Sim A：无克隆 Rasch 上套用 Balanced Core 协议；Sim B：独立模型下的 N_eff / MP 尖峰零基线；Sim C：(1−α)² 检验；Sim D：丢弃平局对 κ 的影响；Sim E：probit 真值下 logit 斜率比 |
| `sim_c2.py` | 强克隆情形下 Iter-R²-Kish 的揭露效果与收敛（需与 `sim_audit.py` 同目录运行） |
| `sim_outputs.txt` | 上述两个脚本 2026-12-13 的完整输出 |

运行方式（0-GPU，约 2 分钟）：

```bash
uv run --no-project --with numpy --with scipy python sim_audit.py
```

```bash
uv run --no-project --with numpy --with scipy python sim_c2.py
```
