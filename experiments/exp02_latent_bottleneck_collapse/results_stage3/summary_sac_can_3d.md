# VAL-02 Stage 3b 真实 3D Franka Panda `CAN` Off-Policy SAC（UTD=10, 纯稀疏二值奖励）

- **严格对齐 CoRL'25 Oral `DSRL` 官方配方**：`32,000` 真实 3D 环境步 × `2` seeds · 外参偏移 `(0.025, -0.02)` · 零 Oracle、零 Reward Shaping · 冻结基座 Zero-Shot = `64.6%` · 耗时 `1155.4s`

| 方法 | 最终 3D Eval SR (Mean±Std) ↑ | 峰值 3D Eval SR (Mean±Std) ↑ | 相对冻结基座增益 |
|---|---:|---:|---:|
| `frozen_flow_shifted` | 64.6% | 64.6% | — |
| `dsrl_sac` | 39.1±1.6% | 79.7±10.9% | +15.1 pp |
| `resip_sac` | 35.9±4.7% | 67.2±4.7% | +2.6 pp |
| **`nscs_sac_ours`** | **25.0±0.0%** | **70.3±4.7%** | **+5.7 pp** |