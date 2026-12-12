# VAL-02 Stage 3b 真实 3D Franka Panda `SQUARE` Off-Policy SAC（UTD=10, 纯稀疏二值奖励）

- **严格对齐 CoRL'25 Oral `DSRL` 官方配方**：`32,000` 真实 3D 环境步 × `2` seeds · 外参偏移 `(0.025, -0.02)` · 零 Oracle、零 Reward Shaping · 冻结基座 Zero-Shot = `31.2%` · 耗时 `1268.2s`

| 方法 | 最终 3D Eval SR (Mean±Std) ↑ | 峰值 3D Eval SR (Mean±Std) ↑ | 相对冻结基座增益 |
|---|---:|---:|---:|
| `frozen_flow_shifted` | 31.2% | 31.2% | — |
| `dsrl_sac` | 15.6±12.5% | 32.8±4.7% | +1.6 pp |
| `resip_sac` | 21.9±6.2% | 40.6±3.1% | +9.4 pp |
| **`nscs_sac_ours`** | **10.9±4.7%** | **26.6±7.8%** | **-4.7 pp** |