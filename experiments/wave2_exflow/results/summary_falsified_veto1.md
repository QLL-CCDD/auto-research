# Wave 2 `P85` (`W2-03 EXFLOW`) 预注册 Veto 1 诚实早停复盘归档

> ⚠️ **[SAC 法医审计状态声明]** 本实验于 `2026-12-12 13:47 CST` 触发预注册 **Veto 1（平凡基准可解否决）** 主动早停止损，已实时终止进程并将 L40S 提前 20 分钟交棒给 `P84 (W2-02 DS-FG)`，严禁重启耗卡。

## 一、严格 FP32 公开 3D `LIBERO-Spatial` 实测证据（3.3B `π0.5`）

- **Stage 1 双峰探针**（[`p85_step1_bimodal_probe.json`](p85_step1_bimodal_probe.json)，10 题 × 2 ep = 20 组首帧，`M=16` 采样，40 步前滚，`wall=766.3s`）：
  - `excl_pink_elephant_hijack_rate = 50.0% (10/20)`（与 `forb_anchor_hit_rate = 50.0%` 逐局 100% 重合）；
  - `bimodal_tasks_out_of_10 = 2/10`（远低于 `5/10` 门槛）；
  - 欠定句 `c_base`（`"pick up the black bowl and place it on the plate"`）320 条采样中 **`299/320 (93.4%)`** 直接飞向目标碗 `bowl_1`（仅 `1/20` 局 `T3 ep=1` 默认偏向禁碗）。
- **Stage 2 30 局配对 CRN 闭环**（[`p85_step2_closed_loop_pi05.json`](p85_step2_closed_loop_pi05.json)，官方 10 题 × 3 trials）：

| 方法（3.3B `π0.5` FP32，公开 `LIBERO-Spatial`） | 闭环成功率 | 均值耗时 | 裁决意义 |
|---|---:|---:|---|
| `oracle_pos` *(官方正向指令)* | **93.33% (`28/30`)** | 276.2 ms | 强基座上界 |
| `vanilla_excl` *(排除式否定指令)* | **50.00% (`15/30`)** | — | 实锤 `-43.33 pp` 粉红大象空间劫持 |
| **`trivial_regex_base`** *(1 行正则删 `that is not ...`)* | **86.67% (`26/30`)** | 275.5 ms | **直接触犯 Veto 1！** 1 行正则借 Scene Shortcut 逼近上界（仅差 `6.67 pp`），任何复杂流场方法无 `≥ +15 pp` 空间 |

## 二、核心科学沉淀
1. 在标准 `LIBERO-Spatial` 上，`π0.5 (3.3B)` 存在强**场景布局记忆捷径（Scene Shortcut）**：即使把全部空间位置短语删光只留 `"pick up the black bowl and place it on the plate"`，它仍能凭背景布局在 `86.67%` 的回合精准抓起目标碗；
2. 排除否定短语 `that is not <forb_loc>` 在 `50%` 的回合会打破该场景捷径并反向把速度场拽向禁碗（`93.33% → 50.00%`），但只要 1 行正则删除否定从句，Scene Shortcut 立刻恢复至 `86.67%`，故**在原生 `LIBERO-Spatial` 上做 `ExFlow` 必触 Veto 1**，果断早停止损。
