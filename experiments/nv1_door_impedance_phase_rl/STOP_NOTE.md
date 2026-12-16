> **[NV1-2.0 Gate-0 诚实止损声明]** 本课题 `NV1-56`（7-DoF Panda `robosuite Door` 力限变阻抗在线 RL）于 `2026-12-15` 完成 `l40s-1` `P157`（80k 步）与 `P163`（修复 7D/13D 熵对齐 + `UTD=1.0` + `120k` 步 + `F_SAFE=160N`）两轮 Stage-0a 实测后，连无约束标称 `O0_nominal_fixed150_sac` 在 `120k` 步下仍为 **`0.0% SR`**（`mean_ret = 91.9`, 正常抓握接触力 `medF=246.1N / p90F=372.5N`），严格触发 `FAIL_FLOOR_DEADZONE`（`oracle_or_nominal_sr = 0.0 < 0.60`），按 `v4.2` 纪律立即诚实止损为 **`L0_FALSIFIED` (`GATE0_FLOOR_DEADZONE`)**。

# STOP_NOTE — NV1-56 (`robosuite Door`) Stage-0a 地板死区止损报告

## 实测数据总表（`results/stage0a_v2_results.json`, NVIDIA L40S 严格 FP32, `120k` steps, `UTD=1.0`）

| 实验臂 | SR (%) | 过载率 (%) | 中位峰值力 (N) | P90 峰值力 (N) | 均值回报 | 耗时 (s) |
|---|---:|---:|---:|---:|---:|---:|
| `O0_nominal_fixed150_sac`（标称无力限 7D） | **0.0%** | 0.0% | 246.1 | 372.5 | 91.9 | 750.3 |
| `B1_hard_fixed60_sac`（困难低刚度 7D） | **0.0%** | 20.0% | 0.0 | 777.3 | -0.7 | 740.4 |
| `B1_hard_fixed240_sac`（困难高刚度 7D） | **0.0%** | 92.0% | 170.3 | 215.5 | — | 749.1 |
| `B2_vices_varkp_lr0.0003`（困难 13D VICES） | **0.0%** | 42.0% | 123.3 | 376.4 | 6.9 | 746.2 |

## 沉淀教训
1. `robosuite Door` 从零纯在线 RL 需 500k–1M 步才能跨越门闩解锁+铰链拉门探索瓶颈，120k 步全员 `0.0% SR`，不满足 Gate-0 15–20 分钟快筛与 `oracle_sr >= 0.60` 要求。
2. 下一步立即切换至 **50k–80k 步即可稳达 `85%–98% SR`** 的公开 7-DoF Panda 基准 **`robosuite 1.4.1 Lift`**，聚焦具有数学上不可调和物理相界的 **易碎轻壳 vs 重质湿滑抓取接触相变（`NV1-57`）**。
