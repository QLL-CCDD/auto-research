> ⛔ **[SAC 法医止损声明]** `W2-08 (TIME-ARROW)` 已于 `2026-12-13` 在 `P102` Gate A（`21.9 min`，严格 FP32）触发预注册硬熔断 **`EARLY_STOP_GATE_A2_VETO5`** 诚实止损，归档为反事实案例。完整 13 方法数据与 SHA-256 核验见 [`results/summary_p102_falsified.md`](results/summary_p102_falsified.md) 与 [`results/p102_w208_timearrow_v2.json`](results/p102_w208_timearrow_v2.json)。

- **核心事实**：官方 `TOPReward` 确实存在非平凡倒放虚假递增（`VOC=+0.7875`）与自然长度 On-Policy 成败倒挂（`AUROC=0.2790`，`BoN4_SR=66.67%`）；但 1 行零额外算力的 `veto1_uniform_m_logodds (1×)` 即达到 `AUROC=0.8888`，显著击败 `2×` 算力的 `ours_timearrow_unif_logodds`（`0.7666`, `-0.1221`, `p=0.016`）；闭环 `BoN4_SR` 上 `ours_timearrow_unif_logodds=72.22%`（`logodds=83.33%`）亦不敌 `0-VLM veto1_pixel_l2 (88.89%)` 与 `0.5× veto1_endpoint_odd_logodds (88.89%)`。
- **处置**：彻底止损冻结，严禁扩表或重启。
