> **[NV8-01 科学止损冻结 · `L0_FALSIFIED`]** 本课题 `NV8-01`（异步延迟多模态相空间锁定二阶一步半群 `ML-PS2`）已于 `2026-12-15 07:56 CST` 经公开 3D 基准（`RoboMimic Square-PH` + `Can-PH`）RTX 5090 严格 FP32 Stage-0b 7 臂对决实证证伪并果断止损，严禁重启调参耗卡。

# `NV8-01` 止损归档说明

## 1. 核心证伪铁证（RTX 5090 严格 FP32，`allow_tf32=False`，`n=100` 互斥初始态，`0/50/100ms` 延迟）

| 延迟档 | `flow16_async_hermite` (`Veto-1`+Flow) | `dsal_fixed` (`2612.14443`) | `veto1_hermite_1step` | `ablation_ps2_unimodal` | **`ours_ml_ps2`** | 净增益（vs 最强 1-step） |
|---|---:|---:|---:|---:|---:|---:|
| **0 ms** (`d=0`) | **77.0%** (`bJerk95=766`, `tauP99=385`) | **55.0%** | 55.0% | 41.0% | 54.0% | **-1.00 pp** (`W/L=19/20`, `Holm-p=1.0`) |
| **50 ms** (`d=1`) | **80.0%** (`bJerk95=782`, `tauP99=383`) | 58.0% | **62.0%** | 41.0% | 51.0% | **-11.00 pp** (`W/L=22/33`, `Holm-p=0.43`) |
| **100 ms** (`d=2`) | **73.0%** (`bJerk95=824`, `tauP99=392`) | **55.0%** | 34.0% | 36.0% | 50.0% | **-5.00 pp** (`W/L=12/17`, `Holm-p=0.46`) |

## 2. 两条可复用的墓碑级物理/工程教训
1. **10 行三次 Hermite 样条（`Veto-1`）极强**：加在 `Flow-16` 上将跨块 `bJerk95` 暴降 **15.8×**（`12,389 -> 782`）、将真实 7-DoF 关节力矩率 `tauP99` 压至全场最低（`383–392`），同时 `Square-PH` 成功率反升至 `56–64%`（证伪了“Hermite 在 `Square-PH` 上会跨模态插值撞毁”的先验假设）。
2. **离散 $M=8$ WTA 二阶相空间半群无法替代连续生成流**：`ours_ml_ps2` 在三档延迟下均负于满配 `dsal_fixed`（修复 `ΔT=H·dt` 与初始夹爪 `-1.0` 后升至 `55–58%`）及 `veto1_hermite_1step`；且单峰二阶相空间（`ablation_ps2_unimodal`）反降至 `36–41%`。
3. **意外发现转交下一课题 `NV8-02` 核查**：`dsal_fixed` 虽 `mean_jerk` 比 `Flow-16` 低 `13×`，但真实 MuJoCo 7-DoF 关节力矩率 `tauP99` 高达 `1,570–1,695 Nm/s`（比 `Flow-16+Hermite` 的 `385` 高 **`4.4×`**），提示无物理包络的 1-step 连续头在强力矩率/接触约束执行器下可能存在根本性缺陷。

## 3. 完整复现产物
- 源码：[stage0a_robomimic_probe.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_01_async_phase_flow/stage0a_robomimic_probe.py)、[stage0b_mlps2_duel.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_01_async_phase_flow/stage0b_mlps2_duel.py)
- 原始数据：[stage0a_results.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_01_async_phase_flow/results/stage0a_results.json)、[stage0b_results.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_01_async_phase_flow/results/stage0b_results.json)
