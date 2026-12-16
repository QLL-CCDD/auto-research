# NV9-02 (Fiber-DSAL) Stage-0a 诚实证伪与科学止损记录

- **日期**：2026-12-15
- **最终状态**：⛔ `L0_STOPPED`（`VETO1_TRIVIAL_BEATEN` / `FAIL_NO_HEADROOM_ALREADY_SOLVED`）
- **实证铁证（Colab 严格 FP32，`robosuite TwoArmLift` 40°–45° 大角度 3D 协同旋转 + 1 步非对称延迟 + 块重规划误差）**：
  1. **正式 6 臂 Stage-0a（`n=25` 配对 CRN，`stage0a_twoarm_results.json`, `sha256=e131d4b270e6291c`）**：
     - `GATE0 VERDICT: FAIL_NO_HEADROOM_ALREADY_SOLVED`（`oracle_fiber_cts RotSR = 68.0% / Lift = 84.0% / Drift95 = 13.1mm / F_int95 = 41.7N`）；
     - `NV1-54` 墓碑强制护栏 **`veto1_sync_pd_nv154`（3 行 Cross-Coupled Sync PD）达 `80.0% RotSR / 96.0% Lift`**（反超 `+12.0 pp`）；
     - `veto1_rel_pd_se3`（3 行 SE(3) 相对位姿 PD）达 `76.0% RotSR / 96.0% Lift / Drift95 = 25.4mm`（`min_drift_ratio = 1.95x < 2.5x`）；
     - `veto1_hermite_per_arm` 达 `72.0% RotSR / 92.0% Lift`。
  2. **同平滑度帕累托终局检验（`n=12` 配对 CRN，自由段零偏置 + 45° 旋转）**：
     - 消除自由接近段延迟后，`ours_fiber_dsal` 达 `91.7% RotSR / 100.0% Lift / Slip 8.3% / Drift95 15.7mm / F_int95 47.6N`；
     - **但超级钢人 `veto1_dsal_plus_relpd`（DSAL + 3 行 SE(3) 相对位姿 PD）直接完全打平**：`91.7% RotSR / 100.0% Lift / Slip 8.3% / Drift95 20.0mm (1.27×) / F_int95 50.5N (1.06×)`！
- **误判核心与零浪费止损**：在真实 3D 柔顺 Panda `OSC_POSE` 阻抗控制下，外挂 3 行 `SE(3)` 相对位姿 PD 叠加标准 `DSAL` 已足以吸收闭链旋转弦高误差并完全打平主纤维丛闭式李群收缩，无 `≥15 pp` SR 或 `≥2.5×` 内力/漂移硬缺口。立即止损省去 `24–34 GPUh` 浪费，转入相邻高余量海域立项 `NV9-03`。
