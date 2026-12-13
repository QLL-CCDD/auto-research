> ⛔ **[SAC 审计状态声明 (L0 / FALS-36)]** 本目录对应课题 `W2-13 (ISO-SHELL SFT)` 已于 `l40s-1` `P111` 触发 `Fuse-1` 诚实证伪早停，经 SAC `audit_preflight --strict` `0 ERROR` 盲核签字归档为 `L0_FALSIFIED`（`FALS-36`），严禁继续续训或耗卡。

# W2-13 (`ISO-SHELL SFT`) `P111` 诚实证伪止损记录（`FALS-36`）

- **唯一事实源状态**：`L0_FALSIFIED` / `FALSIFIED_STOPPED`
- **实测证据**：[`results/p108_w213_isoshell_sft_pilot.json`](results/p108_w213_isoshell_sft_pilot.json)（SHA-256 `8063885e727cc615...`，`Pi0.5-Base 3.6B` FP32, MetaWorld-4 32-demo 600-step SFT, `n=64` mod50 CRN）
- **止损核心结论**：
  - `arm3_ours_isoshell_masked` 虽将 Step-0 28D 幽灵梯度方差 `52.94% → 0.00%`、投影层幽灵更新能量 `90.51%/91.03% → 0.00%`、4D 训练 MSE `0.0678 → 0.0619`，但闭环盲测终态 SR 仅 **`48.44% (31/64)`**，显著劣于原版 32D 基线 **`56.25% (36/64)`**（`-7.81 pp, W=0/L=5, exact McNemar p=0.0625, 95% CI [-15.62, -1.56] pp`）；
  - 揭示少样本 SFT 下 28D 随机幽灵噪声充当隐式 Input-Noise 正则化，代理梯度方差/MSE 改善反而损害闭环泛化。
- **关联档案**：[`SUMMARY.md`](SUMMARY.md) 与 [`docs/FALSIFICATION_LESSONS.md`](../../docs/FALSIFICATION_LESSONS.md)（`FALS-36`）。
