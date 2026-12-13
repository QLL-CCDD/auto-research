> ⛔ **[SAC 审计状态声明 (L0 / FALS-27)]** 本目录对应课题 `CA-03 (Latent-Sphere Momentum)` 已于 0-GPU 逐行代码审计阶段被 SAC 拦截清退并正式止损冻结，严禁重新入队或消耗 GPU 算力。

# CA-03 (`Latent-Sphere Momentum`) 0-GPU 代码审码拦截止损记录（`FALS-27`）

- **唯一事实源状态**：`L0_FALSIFIED` / `FALSIFIED_STOPPED` / `STOP_CODE_AUDIT_FALS27`
- **GPU 消耗**：`0.0 s`（`¥0`，0-GPU 拦截）
- **止损原因**：
  1. `run_p100_ca03_momentum_pilot.py` `L73` 存在事后挑题复测偏置（Cherry-Picking / Double-Dipping）：从 `P91` 统计不显著涨落（`p = 0.388`）中事后挑出 7 题并在同一 `trial 0, 1` 上复测（违反 `Veto 7` / `G5`）；
  2. 强基座 `Pi0.5` 上 `z0_k2 51% > sft_iid 43%`，并无所宣称的均值塌缩前提（违反 `Veto 2`）。
- **关联复盘档案**：[`docs/FALSIFICATION_LESSONS.md`](../../docs/FALSIFICATION_LESSONS.md)（`FALS-27`）。
