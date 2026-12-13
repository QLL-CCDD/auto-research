> ⛔ [SAC 法医止损声明] 本目录对应 `BD-02`（`CHAIN-D3: STEIN-DARE-O2O`），已于 0-GPU 逐行源码审计阶段被 SAC 拦截清退并归档入 `docs/FALSIFICATION_LESSONS.md`（`FALS-27`），L40S GPU 消耗 `0.0s`（`¥0`），严禁重启或重新入队上卡。

# BD-02 (`STEIN-DARE-O2O`) 0-GPU 代码审计止损归档摘要（`FALS-27`）

- **最终定级**：`⛔ L0_FALSIFIED`（`STOP_CODE_AUDIT_FALS27`，0 秒 GPU 消耗）
- **SAC 法医拦截根因**：
  1. **严重离线数据双标（`L667`）**：仅对流策略微调分支注入 150 条离线专家演示 `off_buf` 并执行 250 步 Critic 预热与 50/50 混合采样，却剥夺对照基线 `dsrl_sac` 与 `resip_sac` 的对等离线演示缓冲与 Critic 预热（违反离线数据/预热严格对等红线）；
  2. **缺乏 `>= 3B` 强基座验证（Veto 2 / 门禁 2）**：实验仅基于小型低维状态 `FlowChunkPolicy (hidden=512)`，未搭载 `>= 3B` 预训练强基座。
- **处置**：已从 `l40s-1` 队列彻底清退并删除远端临时目录，归档 `FALS-27`，严禁重启。
