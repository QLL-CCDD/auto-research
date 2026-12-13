> 📌 **[SAC 审计状态声明]** 本目录对应课题 `VLA-03`（TV-SCP / Conformal-Recovery (0ms共形预警自救)）已在唯一事实源 `docs/ideas/master_idea_ledger.json` 正式判定为 **`FALSIFIED_STOPPED`**（`L0_FALSIFIED`），彻底止损冻结，**严禁重跑实验或继续消耗任何 GPU 算力**。

# STOP_NOTE — VLA-03 止损封存声明

- **台账状态**：`FALSIFIED_STOPPED` / `STOP_FALSIFIED_L0`
- **终审裁决**：⛔ L0 P82 v2 完赛证伪止损（扰动集 60.0% vs Vanilla 58.0%, +2.0 pp, p=1.000; 干净集 94.0% < 98.0%）
- **核心实测/证伪证据**：P82 v2 (490 局 π0.5 FP32): 留出干净集 (n=50) TV-SCP FWER 4.0% <= 12.56% 但 SR 94.0% < Vanilla 98.0% (-4.0 pp); 留出物理扰动集 (n=50) TV-SCP 60.0% vs Vanilla 58.0% (pre 44.0%, post 72.0%) 仅 +2.0 pp (5W/4L, exact McNemar p=1.000)，虽胜误报自残基线 Static 52.0% / Periodic 30.0% / Gripper-Kin 32.0%
- **红线/复盘摘要**：错把“击败高频误报警自残基线 Static/Periodic/Gripper-Kin”当系统净增益，忽略 3.3B π0.5 原生视觉闭环已自愈 72% 滑脱；加前期 4 项硬伤（非 IEEEtran 模板、π0.5 Flow-Only AUROC=0.2214 反向、旧版闭环 p=0.3915、Early-Stop 误杀 12.39%），正式止损归档 FALS-20
- **处置说明**：已归档 FALS-20 与 p82_tvscp_disturb_pi05.json，全仓 L3 悬案归零，严禁再耗 GPU
- **权威索引**：见 `docs/ideas/master_idea_ledger.json` 与 `docs/FALSIFICATION_LESSONS.md`。
