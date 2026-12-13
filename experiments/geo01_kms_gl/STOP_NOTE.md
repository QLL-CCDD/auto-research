> 📌 **[SAC 审计状态声明]** 本目录对应课题 `FRONTIER-02`（前馈3D模型自诱导目标漂移 (J_self & KMS-GL)）已在唯一事实源 `docs/ideas/master_idea_ledger.json` 正式判定为 **`FALSIFIED_STOPPED`**（`L0_FALSIFIED`），彻底止损冻结，**严禁重跑实验或继续消耗任何 GPU 算力**。

# STOP_NOTE — FRONTIER-02 止损封存声明

- **台账状态**：`FALSIFIED_STOPPED` / `SELF_FALSIFIED_BY_SAC_REDLINES`
- **终审裁决**：⛔ L0 P80 双指标+Veto 1 诚实自证伪止损（不补跑 P81）
- **核心实测/证伪证据**：P80 (16 公开 LIBERO × 6 架构): 静态绝对深度误差 289–505 mm 压倒时间漂移 (DAv2-Metric-B raw 289.3mm < halo14 300.7mm); 回填 t=0 触犯 Veto 1 (败给 0ms 缓存 z(0)); shadow_on/off 差 <0.03 mm 证伪阴影假说; 零特权闭环抓取 5.56% vs raw 16.67% (p=0.50)
- **红线/复盘摘要**：Veto 1 缓存 z(0) 同义反复 + 6 模型静态绝对深度误差 289–505 mm 压倒漂移 + LIBERO shadow_on/off <0.03 mm 证伪阴影假说 + 闭环 5.56% vs 16.67%
- **处置说明**：已归档 summary_stage3_falsified.md 与 FALS-18，严禁补跑 P81
- **权威索引**：见 `docs/ideas/master_idea_ledger.json` 与 `docs/FALSIFICATION_LESSONS.md`。
