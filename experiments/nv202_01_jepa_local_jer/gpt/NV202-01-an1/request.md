---
id: NV202-01-an1
kind: analyze
topic: NV202-01
from: NV202
evidence: ["experiments/nv202_01_jepa_local_jer/results/stage0a_probe.json", "experiments/nv202_01_jepa_local_jer/run_stage0a_probe.py", "experiments/nv202_01_jepa_local_jer/scope.json"]
budget_gpuh: 0
due: 2026-12-20 18:00
---
请对 `NV202-01` 首轮 Stage-0a 探针结果（`results/stage0a_probe.json`）做严格法医机制分析，回答以下 4 个关键问题并给出最小可证伪下一步方案：

1. **稻草人载体与信息论可预测性诊断**：
   - 实测中 `Oracle_Supervised` 达 99.92% binding，`color_bag_acc` 全臂均达 94.9%–99.5%，但三个 SSL 臂（`LeJEPA_SIGReg` 9.38%、`SACReg_JEPA` 17.13%、`VICReg_NoPred` 9.15%）的 `bag_exact_acc`（4色+4形）均仅 10%–14%，说明它们连**单个物体形状**都未学到。
   - 请核查 `run_stage0a_probe.py` 中：① 14–19px 物体 vs `3x3`（24×24px）块掩码是否把整只随机独立物体完全盖死导致信息论不可预测；② `VICReg_NoPred` 的 `±3px` 微平移是否允许纯颜色直方图捷径；③ `LeJEPA_SIGReg` 出现 `global_erank=20.42`（vs `SACReg=180.3`）是否因 SIGReg 权重/实现偏弱或 `full_tok` 采样所致。

2. **核心科学陷阱：高白噪声 JER ≠ 组合绑定能力**：
   - `SACReg_JEPA` 将 `global_erank` 拉至 180.3、`local_jer_pr` 拉至 23.35（远超 `Oracle_Supervised` 的 7.99！），但 `binding_linear_acc` 仍仅 17.13%。
   - 这是否暴露了**在全像素随机方向 $v \sim \mathcal{N}(0, I_{D_{\text{in}}})$ 上盲目最大化局部 JER 会放大无关背景/像素噪声**的根本缺陷？如果核心假设要站得住，LFRR 应该在什么子空间/扰动分布（如数据流形切空间、跨块/局部 patch 扰动、低频/结构化扰动，或仅对抗 Predictor 梯度对语义局部灵敏度的过度衰减）上施加约束？

3. **区分“实验载体失败”与“科学问题失败”的最小判别方案（≤0.5 GPUh）**：
   - 如果把 Stage-0a 修正为**真收敛、非稻草人的公开基准**（例如标准 `CIFAR-100` 细粒度+超类内区分，或**单物体可部分预测多因子 3D/大物体双物体部分遮挡**确保 `LeJEPA`/`VICReg` 的单属性形状准确率均 ≥80%），如何用最便宜的 4 臂探针判断：
     - (a) 在真正收敛（非崩溃）的标准 LeJEPA / I-JEPA 上，Predictor 梯度是否真的比无 Predictor 基线（VICReg / Barlow Twins）额外压扁局部 JER 并拉低组合绑定/细粒度指标？
     - (b) 若现象成立，LFRR 应采用何种具体的数学算子形式（以及与 IRVAE 刚性等距 JVP、输入高斯噪声、线性 Predictor 等 Veto-1 的区分点）？
     - (c) 若在真收敛载体上依然不存在 Predictor 诱发的 JER 坍缩，给出明确的问题证伪（L0 STOP 并切换至储备切口 JEPA-04）判据。

4. 请按 `GPT_BRIDGE.md` 规范在 `summary` 和 `next` 中给出清晰决策四元行（能支持什么｜最强反例｜下一项及成本｜两种结果各怎么做）。
