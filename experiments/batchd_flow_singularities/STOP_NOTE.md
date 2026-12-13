> ⛔ **[SAC 审计状态声明 (L0 / FALS-27)]** 本目录对应课题 `BD-01 (Dissipative-Flow-QP & Bifurcation-Hysteresis / CHAIN-D1/D2)` 已于 0-GPU 逐行代码审计阶段被 SAC 拦截清退并正式止损冻结，严禁重新入队或消耗 GPU 算力。

# BD-01 (`CHAIN-D1 / CHAIN-D2`) 0-GPU 代码审码拦截止损记录（`FALS-27`）

- **唯一事实源状态**：`L0_FALSIFIED` / `FALSIFIED_STOPPED` / `STOP_CODE_AUDIT_FALS27`
- **GPU 消耗**：`0.0 s`（`¥0`，0-GPU 拦截）
- **止损原因**：
  1. 触犯 `P4` 无精确代数不变量的启发式推理期补丁禁区；
  2. `run_batchd_flow_singularities_pilot.py` `L1393` 将 `Gate A2 vs Veto-1` 门槛放水至 `> 0.0 pp`，且私自剔除 `highfreq_h1` 强对照（违反 `Veto 1 / Veto 4`）。
- **关联复盘档案**：[`docs/FALSIFICATION_LESSONS.md`](../../docs/FALSIFICATION_LESSONS.md)（`FALS-27`）与 [`results/FALS_BD01_0GPU_POSTMORTEM.json`](results/FALS_BD01_0GPU_POSTMORTEM.json)。
