> **[NV8-02 科学止损冻结 · `L0_FALSIFIED`]** 本课题 `NV8-02`（物理时间 DSAL 闭式收缩目标 × 1-NFE MeanFlow 与物理 OU 源核 `DS-FlowMap`）已于 `2026-12-15 11:33 CST` 经公开 3D 基准（`RoboMimic Square-PH + Can-PH`, `n=100`）RTX 5090 严格 FP32 两阶段纯净因果对决（Stage-0b v1 + v2）实证证伪并果断止损，严禁重启调参耗卡。

# `NV8-02` 止损归档说明

## 1. Stage-0a 确认的真实行业缺口（可复用于后续探索）
- 在 `demos=200` (`50ms` 延迟) 下：`oracle_flow16_hermite` 达 **`80.0%`**（`Sq 64% / Can 96%`, `bJerk95=782`, `5.77ms`），而全部主流 1-step 钢人存在显著缺口：`MeanFlow-1NFE+Hermite = 65.0%` (`-15pp`, `bJerk95=3216`), `DSAL = 58.0%` (`-22pp`, `bJerk95=4959`), `Shortcut-1NFE+Hermite = 38.0%` (`-42pp`)。

## 2. Stage-0b v1 & v2 纯净因果证伪铁证（RTX 5090 严格 FP32，`n=100` 互斥初态）

| 延迟档 | `steelman_as_cond_only` (仅喂 $a_s$+MeanFlow) | `steelman_mvp_as_cond` (ICLR'26 Oral MVP+DM1+$a_s$) | `ours_dsal_mf_iid` (DSAL 闭式收缩目标+iid) | `ours_dsal_mf_statOU` (DSAL 目标+单位方差稳态 OU 核) | 净增益（vs 最强满配 1-step） |
|---|---:|---:|---:|---:|---:|
| **50 ms** (`d=1`) | **69.0%** (`48/90`) | 68.0% (`46/90`) | 71.0% (`56/86`) | 57.0% (`40/74`) | `dsal_iid`: **+2.00 pp** (`W/L=16/14`, `Holm-p=1.0`, n.s.)<br>`statOU`: **-12.00 pp** (`p=0.043`) |
| **100 ms** (`d=2`) | 67.0% (`40/94`) | **70.0%** (`52/88`) | 70.0% (`54/86`) | 66.0% (`46/86`) | `dsal_iid`: **+0.00 pp** (`W/L=13/13`, `Holm-p=1.0`, n.s.)<br>`statOU`: **-4.00 pp** (`Holm-p=1.0`) |

## 3. 核心墓碑级教训
1. **警惕信息不对称假涨点**：v1 中 `DSAL目标+a_s+MeanFlow` 看似比无 `a_s` 的 `MeanFlow` 高 `+8 pp`（`73% vs 65%`），但 v2 一旦公平向所有 1-step 钢人喂入同等 `a_s`（`steelman_as_cond_only=69%`, `steelman_mvp_as_cond=68–70%`），DSAL 闭式收缩扰动目标的纯净净增益跌回 `+0.0 ~ +2.0 pp`（完全统计不显著 `Holm-p=1.0`）。
2. **相关 OU 噪声核不适配 JVP MeanFlow**：无论是锚定 `a_s` 的非稳态 OU 桥核（v1: `64%`, `-9 pp`）还是零均值单位边缘方差稳态 OU 核（v2: `57–66%`, `-4 ~ -14 pp`），均破坏了 1-NFE MeanFlow 的闭环稳健性。

## 4. 完整复现产物
- 源码：[stage0a_1step_steelmen_probe.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_02_1step_flow_dsal/stage0a_1step_steelmen_probe.py)、[stage0b_dsflowmap_duel.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_02_1step_flow_dsal/stage0b_dsflowmap_duel.py)、[stage0b_v2_causal_duel.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_02_1step_flow_dsal/stage0b_v2_causal_duel.py)
- 原始数据：[stage0a_nv8_02_results.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_02_1step_flow_dsal/results/stage0a_nv8_02_results.json)、[stage0b_nv8_02_results.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_02_1step_flow_dsal/results/stage0b_nv8_02_results.json)、[stage0b_v2_causal_results.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_02_1step_flow_dsal/results/stage0b_v2_causal_results.json)
