> **[NV1-2.0 0-GPU Veto-1 诚实止损声明]** 本课题 `NV1-55`（手搓单平面斜坡 3D 接触模态跃迁擦拭）于 `2026-12-15` 在上 GPU 前执行的 **0-GPU Veto-1 控制论验尸**（`env_contact_3d.py --veto1-check`）中，调优后的 `Fixed Admittance` 即达 **`96.0% SR (4.0% broken)`**、`Force-Aligned Admittance` 达 **`100.0% SR (0.0% broken)`**，证实单平面连续跟踪无真实 RL 缺口，**0 GPU 消耗立刻诚实止损为 `L0_FALSIFIED` (`VETO1_TRIVIAL_BEATEN`)**，全面切换至国际公认 7-DoF Panda 公开 3D 铰接基准 **`robosuite Door`**（`NV1-56`）。

# STOP_NOTE — NV1-55 0-GPU Veto-1 止损报告

- `T0_LEAKAGE_OK`: `max|Δobs| = 0.0 < 1e-6`
- `NOMINAL_FIXED_ADM`: `100.0% SR, 0.0% broken`
- `ORACLE_PHYS`: `100.0% SR, 0.0% broken`
- `V1_FIXED_ADMITTANCE`: **`96.0% SR, 4.0% broken`**
- `V2_FORCE_ALIGNED_ADMITTANCE`: **`100.0% SR, 0.0% broken`**

**核心教训**：彻底放弃手搓 3-DoF 滑块单面跟踪环境，严格回归国际公认 7-DoF Panda 多阶段非凸接触公开 3D 基准（`robosuite 1.4.1 Door` + `TwoArmLift / NutAssembly`），确保任何 3 行 PD/导纳控制器在非凸接触切换链上为 `0% SR`。
