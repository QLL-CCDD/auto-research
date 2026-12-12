# VAL-02 Stage 3b 真实 3D Franka Panda `SQUARE` Off-Policy SAC（UTD=10, 纯稀疏二值奖励）

- **严格对齐 CoRL'25 Oral `DSRL` 官方配方**：`32,000` 真实 3D 环境步 × `3` seeds · 外参偏移 `(0.025, -0.02)` · 零 Oracle、零 Reward Shaping · 冻结基座 Zero-Shot = `31.2%` · 耗时 `1807.3s`

| 方法 | 最终 3D Eval SR (Mean±Std) ↑ | 峰值 3D Eval SR (Mean±Std) ↑ | 相对冻结基座增益 |
|---|---:|---:|---:|
| `frozen_flow_shifted` | 31.2% | 31.2% | — |
| `dsrl_sac` | 36.5±5.3% | 44.8±5.3% | +13.5 pp |
| `resip_sac` | 38.5±2.9% | 43.8±5.1% | +12.5 pp |
| **`nscs_sac_ours`** | **34.4±5.1%** | **38.5±5.3%** | **+7.3 pp** |