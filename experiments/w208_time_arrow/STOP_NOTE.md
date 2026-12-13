> ⛔ **[SAC 法医止损声明]** `W2-08 (TIME-ARROW)` 经 SAC 独立逐字节盲核 `results/p102_w208_timearrow_v2.json`（`204,238 B`, `bom=False`, SHA-256: `743e619c00a85aa7e28fcc60cf176d39c6d70cf4f9ad85a3e5493435c6f72cc2`），于 `2026-12-13` 正式判定 **`④彻底止损 (L0_STOPPED)`** 并封存。保留原始 JSON 与运行脚本供审计追溯，**严禁在同一视频 VLM 时间反转方向微调提示词/帧数续命**。

# `W2-08 (TIME-ARROW)` SAC 法医止损封存单 (`STOP_NOTE`)

- **运行记录**：`P102` (`p102_w208_timearrow_v2`, `l40s-1`, 严格 `torch.float32`, 0% `RoboDojo`, 总耗时 `1311.03 s ≈ 21.9 min`)
- **自动触发熔断**：`EARLY_STOP_GATE_A2_VETO5`（成功在 Gate A 拦截，节省数小时 Part 2 算力）
- **原始证据**：[`results/p102_w208_timearrow_v2.json`](results/p102_w208_timearrow_v2.json) ｜ [`results/summary_p102_falsified.md`](results/summary_p102_falsified.md)

## 法医级死因解剖

1. **`TOPReward` 基线虚低源于回合帧长混杂（Frame-Count Confounder）**：自然长度 LIBERO 双 backbone 72 eps 中，成功回合均值仅 `11.64` 帧即提前终止，失败回合拖满 `20.89` 帧；原始单 token 似然 `topreward_official` 受变长偏置影响出现严重倒挂（`AUROC = 0.2790`、`BoN4_SR = 66.67%`）。
2. **去除帧长混杂后，单向无时间反转 `1×` 基线显著反超 `2×` 时间箭头**：固定 $M=6$ 均匀采样 + 对数赔率 `veto1_uniform_m_logodds (1×)` 取得全场最高 **`AUROC = 0.8888`**（`Pi0.5 0.9091 / SmolVLA 0.9279`）；减去倒放视频的 `ours_timearrow_unif_logodds (2×)` 反而跌至 **`AUROC = 0.7666`**（`-0.1221`, 95% CI `[-0.2225, -0.0234]`, `p = 0.016`）、`BoN4_SR = 72.22%`（倒放成功视频仍含高语义近目标画面，相减冲淡终态判别力）。
3. **闭环 `BoN4_SR` 被零参数像素运动量与首尾两帧支配**：`0` 参数纯像素帧差 `veto1_pixel_l2`（**`88.89%`**, `mixed = 87.5%`）与 `0.5×` 两帧 `veto1_endpoint_odd_logodds`（**`88.89%`**, `mixed = 87.5%`）双双击败全部 `2×` 8B VLM 全视频时间箭头变体（`72.22% / 83.33%`），且单张末帧 `veto1_final_frame`（`83.33%`）亦追平 `ours_timearrow_logodds`（`83.33%`）。

## 封存处置

- 彻底止损冻结（`L0_STOPPED`），不删档、不续跑、不改题硬凑。
