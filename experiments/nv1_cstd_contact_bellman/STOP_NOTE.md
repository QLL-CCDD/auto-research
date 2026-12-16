# STOP_NOTE — NV1-28 (`CS-TD`)

> **[SAC 审计状态声明]** 本止损结论基于 `4090-D`（NVIDIA GeForce RTX 4090 24GB，严格 `torch.float32` + `allow_tf32=False`）真实 3D 24-DoF 灵巧手接触基准 `AdroitHandPen-v1` 完整 11 臂 Seed 0（120k 步/臂，6 检查点 × 50 唯一初态配对 CRN，全臂 `unique_init_states=50/50`, `determinism_verified=True`，总耗时 `4,312.3s` ~71.9 min，触发 `Fuse-1` 提前终止 Seed 1；详见 [`nv1_cstd_tier1_results.json`](results/nv1_cstd_tier1_results.json)）。因 `Ours` 在 Final SR 与 AUC SR 上均显著落后最强满配基线且与 `Matched-Mean Random Truncation (Veto-1)` 打平，按 Phase 4 客观分流规则**免审直砍止损**。

## 1. 《冷水四问》实测披露表

| 维度 | 实测结论 |
|---|---|
| **Q1. 净增益 $\Delta_{\text{net}}$** | `A6_ours_cstd_zeropriv`：`FinalSR = 16.0%`, `AUC_SR = 10.67%`, `FinalRet = -270.5`；`A7_ours_cstd_priv_ncon`：`FinalSR = 16.0%`, `AUC_SR = 12.67%`, `FinalRet = -386.9`。显著落后于 `B7_pilar_compound`（ICML 2024 `PiLaR`：`FinalSR = 32.0%`, `AUC_SR = 21.00%`, `FinalRet = +974.9`，净差 **`-16.0 pp / -10.33 pp`**）、`B0_1step_lr1e4`（`26.0%`）与 `B4_fixed_5step_sac`（`24.0% / 19.67% / +334.6`），且与杀手级消融 `B8_veto1_matched_random`（`16.0% / 9.67% / -152.3`）基本打平。 |
| **Q2. 分辨区与统计量** | `AdroitHandPen-v1` 120k 步成功进入高质量分辨区（强基线覆盖 `16%–32%`，回报跨度 `-642 ~ +975`），每检查点 50 唯一初态配对盲测（全 11 臂共 3,300 评测局）。 |
| **Q3. 失效边界与核心物理归因** | 1D 撞墙惩罚玩具模型与 3D 灵巧多指接触转笔的物理因果恰好相反：在多指灵巧操作中，**手指接触发力瞬间的动作效果（笔是否受控翻正还是 3–5 步后滑落）需要跨越接触后数步动量演化才能显现**，因此 `Fixed_5Step (+334.6)` 和 `PiLaR (+974.9)` 大幅击败 `1-Step (-642.4)`；而 `CS-TD` 在接触冲量帧强制截断为 `1-step`，反而切断了发力瞬间的长程动量信用传播。 |
| **Q4. 完整性与熔断省卡** | Seed 0 全部 11 臂完整落盘，`Fuse-1` 自动熔断省下 Seed 1 ~72 分钟算力；`4090-D` GPU 登记已结清。 |

## 2. 完整 11 臂实测结果（`AdroitHandPen-v1`, Seed 0, 120k 步）

| Arm | Final SR% | AUC SR% | Final Ret | AUC Ret | Mean `eff_n` |
|---|---:|---:|---:|---:|---:|
| `B0_1step_sac_lr1e4` | 26.0 | 11.00 | -266.8 | -411.8 | 1.00 |
| `B1_1step_sac_lr3e4` | 8.0 | 8.00 | -642.4 | -632.5 | 1.00 |
| `B2_1step_sac_lr1e3` | 16.0 | 10.67 | -132.5 | -540.5 | 1.00 |
| `B3_fixed_3step_sac` | 16.0 | 8.67 | -51.0 | -372.8 | 2.98 |
| `B4_fixed_5step_sac` | 24.0 | 19.67 | +334.6 | -131.0 | 4.95 |
| `B5_mint_action_div` | 22.0 | 10.00 | +100.6 | -365.4 | 1.04 |
| `B6_policy_age_nstep` | 6.0 | 8.33 | -560.3 | -620.6 | 2.40 |
| **`B7_pilar_compound` (ICML 2024)** | **32.0** | **21.00** | **+974.9** | **+196.8** | 2.98 |
| `A6_ours_cstd_zeropriv` | 16.0 | 10.67 | -270.5 | -230.8 | 3.18 |
| `A7_ours_cstd_priv_ncon` | 16.0 | 12.67 | -386.9 | -372.9 | 2.13 |
| `B8_veto1_matched_random` | 16.0 | 9.67 | -152.3 | -307.9 | 3.16 |
