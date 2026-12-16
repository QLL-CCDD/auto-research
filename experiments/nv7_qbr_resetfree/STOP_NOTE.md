# NV7-02 (`QBR-RL`) Stage-0a 诚实止损复盘 (`L0_FALSIFIED · GATE0_FLOOR_DEADZONE`)

## 1. 止损触发原因
在真实公开 3D 机器人基准 **`robosuite 1.4.1` 7-DoF Franka Panda `Lift` (`OSC_POSE`, `table_full_size=0.36m`, 严格 FP32 `allow_tf32=False`, `utd=2`, `lr=3e-4`, `probe_seed=101`)** 上执行 Stage-0a 强基线探针（作业 `p180_nv7_02_stage0a_robosuite_v2`，已过 `T0_LEAKAGE_CHECK_PASS max_abs_diff=0.0` 与 `ARM_PARITY_CHECK_PASS`），实测触发两项硬止损条件：

1. **地板死区（`FAIL_FLOOR_DEADZONE`）**：
   - `A0_Oracle_Episodic_SAC`（每 200 步免费上帝复位）在 `60,000` 环境步（单臂耗时 `1116.5s ≈ 18.6m`）上的独立评测成功率仅为 **`20k: 15.0% -> 40k: 20.0% -> 60k: 5.0%`**（均值回报 `40.4`），远低于 Gate-0 最低可解门槛 `oracle_sr >= 0.60`。从零训练 7-DoF `OSC_POSE` SAC 需 300k–500k 步（单臂 >1.5h，多臂多 seed 超出单卡可负担算力标尺）。
2. **自然物理不可逆悬崖过弱**：
   - 无复位纯连续流 `A1_Naive_ResetFree_SAC` 跑满 `60,000` 步（`1032.0s`）全程仅发生 **`7` 次桌沿坠落**（`1.17 次/10k 步`）；
   - 无门控标准 `A2_FB_RL_FixedSwitch` 跑满 `60,000` 步（`1583.4s`）全程仅发生 **`2` 次桌沿坠落**（`0.33 次/10k 步`），自主归位 `214` 次，未出现文献中宣称的尖锐 Reset-Free Cliff。
3. **叠加高警戒查重风险（`YELLOW`）**：
   - 双路独立查重已揭示顶层“双策略+提前软回收+自动扩张课程”与 `Leave No Trace (ICLR 2018)`、`Example-based Resets (RA-L 2023)`、`RSA (NeurIPS 2025)`、`RISC (ICLR 2024)` 及 `REVERSAL-BENCH (2609.17745)` 高度拥挤。在缺少自然显著物理悬崖的前提下，继续人为缩桌/改奖励强造悬崖会触发人造悬崖红线，故果断在 `~1.0 GPUh` 处止损，完整保留全部源码与实测日志（遵守 `G35`）。

## 2. 留存证据
- 探针脚本：[stage0a_probe_robosuite.py](stage0a_probe_robosuite.py)
- 准度量算子与对决脚本：[qbr_quasimetric.py](qbr_quasimetric.py)、[stage0b_duel_robosuite.py](stage0b_duel_robosuite.py)
- 双路查重日志：[novelty_audit_log.json](novelty_audit_log.json)
- 远端实测日志：[results/p180_stage0a_partial.log](results/p180_stage0a_partial.log)
