# STOP_NOTE — NV4-17 (`J-FASC`) 诚实证伪归档

- **台账编号**：`NV4-17`
- **日期**：`2026-12-15`
- **最终状态**：`L0_FALSIFIED`（`STAGE0_CORE_HYPOTHESIS_FALSIFIED`）
- **保留产物（遵守 G35）**：`stage0_jfasc.py`、`novelty_audit_log.json`（双路 `YELLOW`，16 篇 G36 验真）、`results/stage0_jfasc_eval.json`、`results/train_*.json`、`results/diag_3env_proprio.json`。

## 实测证伪铁证（`4090-D`, 严格 `FP32`, `allow_tf32=False`）

### 1. 首轮 `SafetyAntCircle0-v0` 180k 步闭环探针
- 3 路 SAC_Lag_PID 策略在 180k 步单环境预算下均欠训（`ret = 0.35–0.59, cost = 0.0`），因 `SafetyAntCircle0-v0` 单步奖励量级极小（`~0.005`）且随机翻倒均值步长仅 `27.4`，未能到达 `t_fault ∈ [60, 220]`；
- 同时 56D 全观测（含 16D 非仿射 `circle_lidar`）上 `ControlAffine` 验证集 $R^2 = 0.6257$ 低于黑盒 `MLP`（`0.6852`）。

### 2. 三套高维 MuJoCo 接触基准纯本体广义速度通道终极检验（剥离 lidar + 消除单侧截断整流偏置）
我们在 `SafetyHalfCheetahVelocity-v1` (6-DoF)、`SafetyAntVelocity-v1` (8-DoF)、`SafetyDoggoGoal1-v0` (12-DoF) 的纯本体广义速度增量 $\Delta \dot{q}$ 通道上，以无单侧截断偏置的递推形式直接对比 `Ours (Affine + EG-CR-BRLS)` 与 6 个对照估计器（`HealthNet_GRU 2610.41348`、`Veto1c_Reset_HealthNet`、`Veto1a_Vanilla_RLS_080/090`、`Abl_SingleStep_Ridge`、`Abl_MLP_Autograd_EGCR`）：

| 基准 | Affine $R^2$ | MLP $R^2$ | R1 (`post10` MAE) 最优 vs Ours | R2 OOD (`post10` MAE) 最优 vs Ours |
| :--- | :---: | :---: | :--- | :--- |
| `SafetyHalfCheetahVelocity-v1` (6-DoF) | `0.9064` | **`0.9140`** | `rls80=0.1193` / `mlp_egcr=0.1417` vs **`ours=0.1524`** | `rls80=0.1870` vs **`ours=0.2657`** |
| `SafetyAntVelocity-v1` (8-DoF) | `0.5663` | **`0.6605`** | `ridge=0.1753` / `hnet=0.1771` vs **`ours=0.2994`** | `mlp_egcr=0.2276` / `ridge=0.2597` vs **`ours=0.3403`** |
| `SafetyDoggoGoal1-v0` (12-DoF) | `0.6362` | **`0.7123`** | `hnet=0.1111` / `ridge=0.1279` vs **`ours=0.2346`** | `hnet_reset=0.1794` / `ridge=0.1798` vs **`ours=0.2614`** |

## 物理根因（永久避坑）
1. **宏观 RL 多子步接触动力学打破全局控制仿射性**：MuJoCo 瞬时欧拉-拉格朗日方程仅在单个积分微步 $\Delta t \approx 2\text{ ms}$ 呈精确仿射；但在 `frame_skip = 5–10` 的宏观 RL 步长中，多子步足地冲击、粘滑摩擦切换与关节限位使 $\Delta \dot{q}$ 对 $a_t$ 呈现显著非仿射非线性，3 套基准上 `ControlAffine` $R^2$ 均被普通黑盒 `MLP` 压制（在 8-DoF/12-DoF 四足上差距高达 **8–10 个百分点**）。
2. **RLS 变点选择性重置在非高斯接触尾噪下全面败于平凡 `Veto-1`**：高仿射 $R^2$ 的 HalfCheetah 上被平凡遗忘因子 **`Veto1a_Vanilla_RLS_080`** 反杀（`0.1870 vs 0.2657`）；多接触四足 Ant/Doggo 上被无递推 **`SingleStep_Ridge`** 与监督 **`HealthNet_GRU`**（`arXiv:2610.41348`）全面压制。
3. **结论**：核心假设被三套真实 3D/高维 MuJoCo 基准一致证伪，立即零留恋止损归档，严禁复燃“宏观多子步学习型仿射雅可比 + 选择性重置 RLS”路线。
