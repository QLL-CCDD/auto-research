> 📌 **[SAC 审计状态声明]** 本目录对应课题 `FRONTIER-03`（VLA-RL 奖励诱导语义剥离与跨指令互信息锚定 (CI-KL)）已在唯一事实源 `docs/ideas/master_idea_ledger.json` 正式判定为 **`FALSIFIED_STOPPED`**（`L0_FALSIFIED`），彻底止损冻结，**严禁重跑实验或继续消耗任何 GPU 算力**。

# STOP_NOTE — FRONTIER-03 止损封存声明

- **台账状态**：`FALSIFIED_STOPPED` / `FALSIFIED_CLEANLY`
- **终审裁决**：⛔ L0 P81 严格 FP32 证伪止损（RL 反事实 F.Succ 43.3% → 50.0%, +6.67 pp 方向相反）
- **核心实测/证伪证据**：P81 RLinf-Pi05-SFT vs PPO (官方 openpi C1 校准, 严格 FP32 Bit-Exact CRN): 标准 LIBERO (n=20) 90.0% → 95.0% (+5.0 pp); 官方 LIBERO-CF 全 35 题 (n=60) F.Succ 43.3% → 50.0% (+6.67 pp, p=0.289 方向相反), B.Succ 30.0% → 31.7%, 语言灵敏度 +16.96%
- **红线/复盘摘要**：预注册证伪红线触发：开源 RLinf-Pi05-PPO 在反事实语言套件上不仅未发生语义剥离掉点，反而高于 SFT (+6.67 pp) 且语言灵敏度上升 +16.96%
- **处置说明**：已归档 FALS-19 诚实止损，零 CI-KL 续训算力浪费
- **权威索引**：见 `docs/ideas/master_idea_ledger.json` 与 `docs/FALSIFICATION_LESSONS.md`。
