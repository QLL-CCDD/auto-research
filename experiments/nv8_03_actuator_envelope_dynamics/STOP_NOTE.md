> **[NV8-03 科学止损冻结 · `L0_FALSIFIED`]** 本课题 `NV8-03`（500Hz 硬件关节力矩率硬包络内生一步连续动力学动作头）已于 `2026-12-15 12:35 CST` 经公开 3D `RoboMimic` (`Square-PH + Can-PH`) 物理法医审计证伪并果断止损，严禁重启耗卡。

# `NV8-03` 止损归档说明

## 1. 法医自检拆穿假悬崖（严格遵守 `G20`）
- Stage-0a 初跑中（[stage0a_nv8_03_results.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_03_actuator_envelope_dynamics/results/stage0a_nv8_03_results.json)），`R1/R2/R3` 看似拉出 `+48 ~ +80 pp` 缺口，但法医审计立即发现 `clamp% = 100%` 源于两项人为设置偏差：`tau_abs_limit = 18–40 Nm` 低于 Franka Panda 自身静态重力补偿力矩，且 `t=0` 初始力矩误设为 `0.0` 引发首步瞬态尖峰。

## 2. 真实 Panda 硬件规格（`tau_abs = 87 Nm` + FCI `1000 / 500 / 250 Nm/s`）专家法医复验
- 修正静态重力补偿初值与真实 `87 Nm` 限额后，10 条官方人类专家演示实测（`Square-PH`）：
  - `zoh_raw`: `tr=1000` 达 `80.0%` (`sub_clamp=19.54%`)，`tr=500` 为 `50.0%`，`tr=250` 为 `30.0%`；
  - **3 行经典底层 500Hz 一阶力矩低通滤波 `veto1_lpf_a012` (`lpf = 0.88*lpf + 0.12*raw`)**：直接将 `tr=250` 成功率翻倍拉至 **`60.0%`**，将 `tr=1000` 违约率从 `19.54%` 暴降 **`3.3×`** 至 **`5.87%`**，甚至超过 2× 时间拉长开环 Oracle（`50.0%`）。
- 结论：底层 500Hz 力矩率保护属于低层硬件滤波问题，3 行经典低通 `Veto-1` 已强力化解，不构成需要独立神经网络一步动作头解决的真痛点；果断 0-Stage0b 止损。

## 3. 完整复现产物
- 源码：[stage0a_envelope_probe.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_03_actuator_envelope_dynamics/stage0a_envelope_probe.py)
- 原始数据：[stage0a_nv8_03_results.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_03_actuator_envelope_dynamics/results/stage0a_nv8_03_results.json)
