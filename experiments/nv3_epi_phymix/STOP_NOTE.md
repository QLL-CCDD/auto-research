# STOP_NOTE: NV3-05 (EPI-PHYMIX) 诚实证伪与止损归档

- **结案日期**：2026-12-15
- **最终裁决**：`L0_FALSIFIED` / `VETO1_TRIVIAL_BEATEN`（跨双 3D 基准无法稳定击败 1 行 `SlidingWindow_Veto1`）
- **4090-C 完整 5-Seed × 7 臂实测结果（[nv3_05_epi_phymix_tier1.json](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv3_epi_phymix/results/nv3_05_epi_phymix_tier1.json)，77,196s FP32）**：
  - **`HalfCheetah-v5`（17D 稠密观测，0 死通道）**：`Ours_EpiPhyMix_Only = 2721.8 ± 316.4` 净胜最强基线 `SlidingWindow_Veto1 = 2268.1 ± 464.9`（**`+20.0%`**，4/5 胜，`t=+2.62, p=0.0588`，`CI95=[+156.3, +750.9]`），`P2_Shift` 翻倍（`1325.7` vs `642.1`），`P3_E20k` `+69.0%`（`2298.6` vs `1360.6`），`wP1(P1/P2/P3) ≈ 0.87 / 0.035 / 0.83`。
  - **`Ant-v5`（105D 高维观测，含 54 维恒零通道 + 51 维含稀疏外接触力）**：`Ours_EpiPhyMix_Only = 452.1 ± 46.1` 惨败于 `SlidingWindow_Veto1 = 1490.8 ± 225.8`（**`-69.7%`**，**0/5 胜**，`t=-10.03, p=0.0006`），退化至 `Vanilla_FullBuf_SAC = 435.2`，且 5/5 Seeds 的 `wP1_P2` 均高达 `0.657–0.870` 未触发静音。
- **RTX 5090 (`qianlei-2`) 根因消融验证（[probe_perdim_v2.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv3_epi_phymix/probe_perdim_v2.py)，`Ant-v5` seed=101）**：
  - 升级为**逐维标准化马氏残差 + 无监督活跃通道门控（`active_dims=80.4`）+ 严格总 `batch_size=256` 同算力**后，`Ours_PerDim_256` 仍仅得 `NS_AUC = 572.6` vs `SlidingWindow_Veto1 = 1428.2`（`-59.9%`），`wP1_P2` 仍高达 `0.668`。
- **第一性原理死因（高维认知盾牌-策略偏移悖论）**：
  - 在高维复杂 3D 状态空间（`Ant-v5` 105D）中，物理突变同时引发策略与状态流形偏移，导致旧物理 Phase-1 样本落在新窗口微动力学集成支撑集之外并产生极高认知方差 `epi_var`；分母 `sigma_pre + lam_epi * epi_var` 的认知盾牌因而把真正过时的 Phase-1 样本误判为“未访问 OOD 状态”强行保护（`wP1_P2 ≈ 0.67–0.87`），使去污彻底失效。若撤掉认知盾牌则复发 `NV1-26` 的平稳期误杀病灶。
- **决策**：零护短诚实止损入墓碑，保留全部源码与 JSON，零空窗切换至已备妥双路查重包的 `NV3-06 (PULLBACK-SAC)`。
