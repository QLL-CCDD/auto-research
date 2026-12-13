> 📌 **[SAC 审计状态声明]** 本目录对应课题 `W2-01`（ASYM-CAM-KV (双视角时空不对称块 KV 复用)）已在唯一事实源 `docs/ideas/master_idea_ledger.json` 正式判定为 **`FALSIFIED_STOPPED`**（`L0_FALSIFIED`），彻底止损冻结，**严禁重跑实验或继续消耗任何 GPU 算力**。

# STOP_NOTE — W2-01 止损封存声明

- **台账状态**：`FALSIFIED_STOPPED` / `STOP_FALSIFIED_VETO4`
- **终审裁决**：⛔ L0 P86 实测证伪（Vanilla 91.7% → BlockCausal-K1 83.3% → SlowBase K=8 12.5%, -79.2 pp, p=4e-6）
- **核心实测/证伪证据**：P86 (p83_w201_asym_cam_kv.json, 3.3B RLinf-Pi05-130-SFT FP32): Part1 K=8 vs Vanilla-DenseTrim 提速 1.306x/1.549x/1.656x (NFE=10/3/2, max_abs_diff=2.384e-7); Part2 n=24 CRN 闭环 Vanilla 91.67% (22/24) -> BlockCausal-K1 83.33% (20/24, p=0.625) -> SlowBase-FastWrist K=8 12.50% (3/24, -79.17pp, 19W/0L, p=3.81e-6)
- **红线/复盘摘要**：discrete_state_input=False 的双摄 VLA 以第三视角作唯一全局视觉本体闭环反馈，禁止跨多周期冻结第三视角 KV (VETO4_NO_VANILLA_GAIN)
- **处置说明**：已归档 FALS-22，避开跨帧冻结相机 KV 雷区
- **权威索引**：见 `docs/ideas/master_idea_ledger.json` 与 `docs/FALSIFICATION_LESSONS.md`。
