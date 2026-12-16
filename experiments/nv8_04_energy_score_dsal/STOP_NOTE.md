# NV8-04（ES-DSAL）0-GPU 止损说明（NOVELTY_RED）

- **课题 ID**: `NV8-04`（`experiments/nv8_04_energy_score_dsal`）
- **原构想**: 以严格恰当 Sobolev 能量评分（Energy Score）替代 `DSAL (arXiv:2612.14443)` 的确定性 MSE，通过共享低维噪声潜码实现无自举、无 JVP 的 1-Step 连续动力学多模态动作生成。
- **止损裁决**: **`L0_FALSIFIED / NOVELTY_RED`（0 GPU 消耗提前止损）**。
- **双路独立查重核心证据**（`novelty_audit_log.json`）：
  1. **`Energy Policy`（`arXiv:2510.12483` / OpenReview `6AD3JuMxxg`, ICLR 2026）**：已提出使用严格恰当 Energy Score + 噪声注入轻量网络实现单次前向（1-step, zero-JVP, zero-teacher）多模态连续动作预测，且已在 **RoboMimic**、Meta-World、MimicGen、PushT、Franka Kitchen 全面评测。
  2. **`ESP: Energy-Score Policy for One-Step Multimodal Action Generation`（`arXiv:2610.07696`, 2026-10-06, MSRA-Tokyo）**：几乎逐字撞车，使用 $K$-sample 无偏 Energy Score 替代 MSE 做无教师 1-step 多模态动作块生成，直接对标 Flow Matching 与 MeanFlow。
  3. **`Energy-Score Stabilized Attentive Mixture-Density Policy`（`arXiv:2610.25401`, IROS 2026）**：同样使用 Energy Score 替代 NLL 训练单次前向多模态机器人运动策略。
  4. **同期非迭代 1-step 策略密集撞车**：`IDP (2606.01098, NeurIPS 2026)`、`DFP (2605.07727, NeurIPS 2026)`、`IMLE Policy (2502.12371, RSS 2025)`、`TBSM (2607.18198)`、`DSAL (2612.14443)`。
- **结论**: 在 `Energy Policy (2510.12483)` / `ESP (2610.07696)` 与 `DSAL (2612.14443)` 均已发表的前提下，叠加 Sobolev 导数项的 `ES-DSAL` 属于高危 A+B 拼接（incremental repackaging），严格按 `v4.2` 规范在 0-GPU 阶段立即止损并切换至非撞车大格局方向 `NV8-05`。
- **源码留存**: [stage0_es_dsal_duel.py](file:///c:/Users/33539/Desktop/auto/auto-research/experiments/nv8_04_energy_score_dsal/stage0_es_dsal_duel.py) 按 `G35` 原样保留，未上卡执行。
