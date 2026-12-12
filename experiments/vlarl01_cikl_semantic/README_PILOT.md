# FRONTIER-03 (`VLARL-01 / CI-KL`) — ⛔ 实证证伪止损归档

> **终局状态**：已于 `2026-12-12` 通过 `l40s-1` `P81`（`p81_frontier03_vlarl_cf`）完成严格 FP32 配对 CRN 闭环证伪，裁决 **`STOP_FALSIFIED`**（`FALS-19`，触犯 `VETO2_STRONG_BACKBONE_IMMUNE`）。

- **终局实证报告**：[`results/summary_p81_falsified.md`](results/summary_p81_falsified.md)
- **原始无 BOM UTF-8 数据**：[`results/p81_frontier03_vlarl_cf.json`](results/p81_frontier03_vlarl_cf.json)
- **可复现正式脚本**：
  - `download_rlinf_pi05.py`：下载官方配对权重 `RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT` 与 `RLinf/RLinf-Pi05-PPO-LIBERO-130`
  - `calibrate_rlinf_pi05_alignment.py`：官方 `openpi` `pi05_libero` 推理配方校准探针（实测标准 `libero_object` 3/3 = 100%）
  - `run_p81_vlarl_cf.py` & `run_l40s_p81.sh`：标准 LIBERO 锚定（`n=20`）+ 官方全 35 题 `LIBERO-CF`（`n=60`）严格 FP32 配对 CRN 闭环评测
- **核心结论**：标准 LIBERO `90.0% → 95.0% (+5.0 pp)`，官方 `LIBERO-CF` `F.Succ 43.33% → 50.00% (+6.67 pp, exact McNemar p=0.289)`、`B.Succ 30.00% → 31.67% (+1.67 pp, p=1.000)`、语言灵敏度 `+16.96%`；未出现稀疏奖励诱发语义剥离，不再投入 CI-KL 续训算力。
