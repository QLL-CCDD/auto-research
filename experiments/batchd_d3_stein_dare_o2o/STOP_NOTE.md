> ⛔ **[SAC 审计状态声明 (L0 / FALS-27)]** 本目录对应课题 `BD-02 (STEIN-DARE-O2O / CHAIN-D3)` 已于 0-GPU 逐行代码审计阶段被 SAC 拦截清退并正式止损冻结，严禁重新入队或消耗 GPU 算力。

# BD-02 (`STEIN-DARE-O2O`) 0-GPU 代码审码拦截止损记录（`FALS-27`）

- **唯一事实源状态**：`L0_FALSIFIED` / `FALSIFIED_STOPPED` / `STOP_CODE_AUDIT_FALS27`
- **GPU 消耗**：`0.0 s`（`¥0`，0-GPU 拦截）
- **止损原因**：
  1. `run_d3_stein_dare_3d_pilot.py` `L667` 严重双标作弊：仅给自家方法喂 150 条离线专家演示预热 Critic，却剥夺对照基线 `DSRL` / `ResiP` 的离线演示缓冲（违反 `Veto 1 / Veto 3`）；
  2. 全程缺乏 `>= 3B` 强基座验证（违反 `Veto 2`）。
- **关联复盘档案**：[`docs/FALSIFICATION_LESSONS.md`](../../docs/FALSIFICATION_LESSONS.md)（`FALS-27`）与 [`results/FALS_BD02_0GPU_POSTMORTEM.json`](results/FALS_BD02_0GPU_POSTMORTEM.json)。
