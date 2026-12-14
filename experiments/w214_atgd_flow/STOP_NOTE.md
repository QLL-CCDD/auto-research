> **[SAC 审计状态声明]** 本课题 **`W2-14 (ATGD)`** 已于 `2026-12-14` 正式裁定为 **`FALSIFIED_STOPPED (L0_FALSIFIED)`**（经 `P112` `l40s-1` 真实 3D 闭环盲测触发 `EARLY_STOP_FUSE1` 早停，严禁擅自重启或追加 GPU 算力）。

# W2-14 (`ATGD`) 止损结案单（`P112` Tier-1 证伪）

## 置顶：《冷水四问披露表》

| 冷水问 | 诚实核实结论 |
|---|---|
| **Q1. 原始实测胜负与门禁结果** | `P112`（`RoboMimic PickPlaceCan` 84×84 RGB, 50 demos, `n=50` CRN 严格 FP32，`1582.8s`）：`B0_vanilla_vpred` `final@4000 = 78.0% (best@2000 = 84.0%)` vs `Ours_ATGD` `final@4000 = 82.0% (best@4000 = 82.0%)`；**`final Δ = +4.0 pp`（配对 `W/L = 4/2`, McNemar $p = 0.6875$ 不显著），`best Δ = -2.0 pp`（最佳检查点反输基线）**，触发预设 **`EARLY_STOP_FUSE1`** 自动早停。 |
| **Q2. 代理指标与闭环表现是否脱节** | 存在典型代理-闭环脱节：`Ours_ATGD` 虽将编码器高/低噪声条件方差比压半（`38.99× → 18.16×`）、低噪 `val_v_mse_lo` 微降（`2.6071 → 2.5310`），但下游对象位姿探针 `probe_r2_obj` 反而变差（`-0.1228 → -0.1470`），闭环成功率无统计显著收益。 |
| **Q3. 边界与未跑对照说明** | 因 `Ours_ATGD` 连 `B0_vanilla_vpred` 都未在 `Fuse 1` 中显著胜出，脚本自动熔断跳过后续 5 臂对照（`lr_enc=0.1x/0.3x`、`Frozen/KI`、`Min-SNR`、`LCF`、`1-w(t)`），直接省卡止损，无须继续烧卡补对照。 |
| **Q4. 证据资产与校验哈希** | 原始结果已入库：`results/p109_w214_atgd_pilot.json`（`13,805 bytes`，SHA-256 `033d2538703f0c9d351e42e7391f64f3c07972d9a343c5bac358b0f05759048d`），与 `novelty_audit_log.json`、`run_p109_w214_atgd_pilot.py`、`run_l40s_p109_w214.sh` 一并归档，不再投入任何算力。 |
