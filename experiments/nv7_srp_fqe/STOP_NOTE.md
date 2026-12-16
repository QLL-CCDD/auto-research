# NV7-03 (`SRP-FQE`) 强制纠偏与 Stage-0 诚实止损复盘 (`L0_FALSIFIED · GATE0_G27_FAILED`)

## 1. 止损与纠偏原因
1. **事实性失真硬伤（2D 平面环境误标 3D）**：`stage0_hopper_srpfqe.py` 使用的 `Gymnasium Hopper-v5` 为经典 **2D 平面三连杆单腿跳环境**（$x$-$z$ 平面，`obs_dim=11, act_dim=3`），绝非公开真实 3D 机器人操控基准。
2. **Stage-0 实测触发 `G27` 零效应对照崩塌**：
   - 在 `P184` (`p184_nv7_03_stage0_hopper_srpfqe`, `l40s-1` FP32 `allow_tf32=False`) 的零物理偏移对照 `R0_G27_ZeroShift`（Source = Target）中，16 个跨家族策略的纯离线 FQE 家族集体崩溃：`A1_Source_FQE` Spearman $\rho = -0.1500$（`nMAE = 0.6732`）、`A3_Naive_Mixed_FQE` $\rho = -0.0647$、`B4_Ours_SRP_FQE` $\rho = -0.0853$（`nMAE = 0.6755`），全面输给 `A5_Direct_MB_OPE`（$\rho = +0.4382, \text{nMAE} = 0.1750$）。离线 1800 步 FQE 在独立行为策略分布偏移下甚至无法完成同动力学策略排序，直接证伪立项前提。
3. **赛道生态位聚焦**：全仓 `ICML 2027` 评测生态位已由唯一主力 `BENCH-04` 占据，遵照探索战线总管 2.0 纠偏要求，果断终止 `P184` 释放 `l40s-1` GPU，完整保留源码与实测日志（遵守 `G35`），立即切向 **`RSS 2027 / IROS 2027` 真实公开 3D 操控物理排障与闭环自适应控制**。

## 2. 留存证据
- 探针源码：[stage0_hopper_srpfqe.py](stage0_hopper_srpfqe.py)
- 双路查重日志：[novelty_audit_log.json](novelty_audit_log.json)
- 远端实测日志：[results/p184_stage0_partial.log](results/p184_stage0_partial.log)
