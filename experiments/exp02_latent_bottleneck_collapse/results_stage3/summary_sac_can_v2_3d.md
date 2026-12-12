# VAL-02 Stage 3b 真实 3D Franka Panda `CAN` Off-Policy SAC（UTD=10, 纯稀疏二值奖励）

- **严格对齐 CoRL'25 Oral `DSRL` 官方配方**：`32,000` 真实 3D 环境步 × `3` seeds · 外参偏移 `(0.025, -0.02)` · 零 Oracle、零 Reward Shaping · 冻结基座 Zero-Shot = `64.6%` · 耗时 `1710.4s`

| 方法 | 最终 3D Eval SR (Mean±Std) ↑ | 峰值 3D Eval SR (Mean±Std) ↑ | 相对冻结基座增益 |
|---|---:|---:|---:|
| `frozen_flow_shifted` | 64.6% | 64.6% | — |
| `dsrl_sac` | 60.4±18.5% | 72.9±12.8% | +8.3 pp |
| `resip_sac` | 72.9±5.3% | 77.1±3.9% | +12.5 pp |
| **`nscs_sac_ours`** | **55.2±10.3%** | **67.7±6.4%** | **+3.1 pp** |