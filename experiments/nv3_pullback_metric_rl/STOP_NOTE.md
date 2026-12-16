# STOP_NOTE: NV3-06 (PULLBACK-SAC) 诚实证伪与止损归档

- **结案日期**：2026-12-15
- **最终裁决**：`L0_FALSIFIED` / `VETO4_NO_VANILLA_GAIN`（高维 `Ant-v5` 3-Seed 未能击败 20k `SlidingWindow_LN_SAC`）
- **4090_first_use (RTX 5090) 双环境 3-Seed × 4 臂完整实测（[nv3_06_stage0b_multiseed.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv3_pullback_metric_rl/results/nv3_06_stage0b_multiseed.json)，`probe_seeds=(11, 22, 33)`，严格 FP32）**：
  - **`HalfCheetah-v5`（6-DoF, 17D）**：`Ours_Pullback_CtrlEnt = 1564.5` vs `AES_ICML26 = 1341.4` (`+16.6%`, 3/3 胜) vs `SlidingWindow = 1236.7` (`+26.5%`) vs `Diag_Pullback = 1377.5` (`+13.6%`)；但分 Seed 高度不均（`s=11: +3.7%`, `s=22: -0.1%`, `s=33: +43.6%` 靠单点拉高）。
  - **`Ant-v5`（8-DoF, 105D）**：`Ours_Pullback_CtrlEnt = 824.0` (`884.8 / 724.9 / 862.4`) **输给** `SlidingWindow_LN_SAC = 844.1` (`772.6 / 857.0 / 902.7`, **`-2.4%`**, 1/3 胜) 且输给 `Diag_Pullback = 842.7` (`-2.2%`)；仅略胜 `AES_ICML26 = 805.3` (`+2.3%`)。
- **第一性原理死因（与 NV3-05 共同暴露的短窗口高维前向模型铁律）**：
  1. 在 105D 含稀疏外接触力噪声的 `Ant-v5` 上，2048 步短窗口控制仿射前向模型 $B_\psi(s)$ 估计噪声严重钝化了死关节权威辨识（`g_dead ≈ 0.37~0.58` 远高于真实 `0.0025`），导致拉回预条件信噪比下降；
  2. 现代 `LN-SiLU-SAC + AdamW + 20k SlidingWindow` 在 35k 步内自带参数级二阶矩自适应，足以自行吸收 8 维动作耦合与缩放，使高维噪声雅可比预条件在 `P2_Shift` 上相对 `SlidingWindow` 失去净优势。
- **决策**：果断免跑 10h 正式 Tier-1，诚实止损归档，保留全部代码与 JSON；下一课题 `NV3-07` **彻底放弃依赖高维全状态前向模型 $s'=f(s,a)$ 的路线**，转向**维度无关（Dimension-Invariant）的在线 RL 核心训练动力学与非平稳控制机理**！
