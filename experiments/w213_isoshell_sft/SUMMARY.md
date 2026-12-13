# W2-13 (`ISO-SHELL SFT`) Tier-1 实证总结与诚实证伪报告（`L0_FALSIFIED`）

> **最终裁决**：**`L0_FALSIFIED`（触发 Fuse 1 止损早停，停止投入后续算力）**  
> **运行作业**：`l40s-1` `P111` (`p111_w213_isoshell_sft_v2`)，严格 FP32（813 参数 + 5 浮点 buffers 全检通过），耗时 `7,206.4s`，峰值 CPU RAM `7.99 GB`  
> **证据主档案**：`experiments/w213_isoshell_sft/results/p108_w213_isoshell_sft_pilot.json`（SHA-256: `8063885e727cc61573a940054bf25fdc8a53a59d087a10f617a13d18977f501d`）  
> **防撞车档案**：`experiments/w213_isoshell_sft/novelty_audit_log.json`（双路 28 查询，`verdict: GREEN`）

---

## 冷水四问披露表（PLAYBOOK v4.0 强制置顶）

| 披露维度 | 实测结论（无美化、无筛选） |
|---|---|
| **Q1. 满配真基线净增益（$\Delta_{\text{net}}$）** | **`-7.81 pp`**（`arm3_ours_isoshell_masked = 48.44%` vs 官方基线 `arm0_vanilla_32d = 56.25%`，`W=0 / L=5`，McNemar 精确双侧 $p = 0.0625$，配对 Bootstrap 95% CI `[-15.62, -1.56] pp`）。**未超越基线，反而显著劣于原版 32D 随机噪声 SFT**。 |
| **Q2. 榜单余量与单骨干拆解** | 单一骨干 `Pi0.5-Base (3.6B, FP32)` + `MetaWorld-4`（`door-open-v3 / drawer-open-v3 / pick-place-v3 / basketball-v3`，每题 8 demos 共 32 demos，`mod 50` 严格互斥盲测 `n=64`）。基线 `56.25%` 精准落在 **25%–75% 黄金有效分辨区**（Zero-Shot 起点 `0.00%`）。 |
| **Q3. 失效边界（Where It Fails）** | **在全部 4 个子任务中无一胜出（0 胜 2 平 2 负）**：`door-open-v3` `81.25%` vs `100.00%`（`W=0, L=3`）；`basketball-v3` `0.00%` vs `12.50%`（`W=0, L=2`）；`drawer-open-v3` `100.00%` vs `100.00%`（平）；`pick-place-v3` `12.50%` vs `12.50%`（平）。 |
| **Q4. 最小切片样本量** | 总盲测 `n = 64`（64 个互异初始态，4 题 × 16 局，CRN 复现误差 `0.0`），单任务 `n = 16`，总不一致对 `W + L = 5`（因 `Fuse 1` 触发早停，未扩展多 seed 与后 3 臂）。 |

---

## 一、完整实验结果对账（来自原始 JSON）

### 1. Step-0 300M 全参数梯度方差审计（代理机理成立）
固定相同 batch 与有效 4D 噪声，仅重采 28D 幽灵维度噪声（FP64 2-pass 在线二阶矩）：

| 实验臂 | 28D 幽灵梯度方差占比 | 与真期望梯度平均余弦 | 梯度信号 $L_2$ |
|---|---:|---:|---:|
| `arm0_vanilla_32d`（官方 32D） | **52.94%** | 0.715 | 0.807 |
| `arm1_veto1a_masked_loss`（`openpi#871` 仅 Mask Loss） | **47.82%** | 0.746 | 4.967 |
| `arm2a_veto1b_zeropad_masked`（`GR00T#741` 输入置零） | 0.00% | 1.000 | 9.278 |
| `arm2b_veto1c_rescaled_zeropad`（Inverted-Dropout $\sqrt{8}$） | 0.00% | 1.000 | 43.914 |
| `arm3_ours_isoshell_masked`（Ours：$t\cdot C_g$ 球壳） | **0.00%** | **1.000** | 5.822 |

### 2. 600 步少样本 SFT 权重更新审计与闭环盲测曲线（闭环因果假说证伪）

| 实验臂 | step 0 | step 200 | step 400 | **step 600（终态）** | `DIAG_Z0` 零起点 | 终态 4D 训练 MSE | 幽灵输入/输出更新能量占比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm0_vanilla_32d` | 0.00% | 35.94% (23/64) | 45.31% (29/64) | **56.25% (36/64)** | 53.12% (34/64) | 0.0678 | 90.51% / 91.03% |
| `arm3_ours_isoshell_masked` | 0.00% | 34.38% (22/64) | 43.75% (28/64) | **48.44% (31/64)** | 53.12% (34/64) | **0.0619** | **0.00% / 0.00%** |
| **差值（Ours − Vanilla）** | 0.00 pp | -1.56 pp | -1.56 pp | **-7.81 pp (`W=0, L=5`)** | 0.00 pp | -0.0059 | -90.51 pp / -91.03 pp |

- **Fuse 1 裁决**：`decision = "EARLY_STOP_FUSE1_GAIN_LT_10PP"`（要求 `ours_final >= 15%` 且 `ours_final - vanilla_final >= +10 pp`；实测 `-7.81 pp`，直接省去剩余 3 臂约 2 小时 GPU 算力）。

---

## 二、核心科研证伪洞见（可供 `FALSIFICATION_LESSONS.md` 归档）

1. **“代理指标高度显著 ≠ 闭环泛化收益”经典反例**：
   - 本实验精确证实了 `arm0_vanilla_32d` 在 4D 机器人少样本 SFT 中确实存在 **52.94% Step-0 幽灵梯度方差**与 **>90% 投影层幽灵更新能量占比**；`arm3` 亦如理论预期将其双双降至 **0.00%** 且使 4D 训练 MSE 降得更低（`0.0619 < 0.0678`）。
   - 然而，在 32 条极少样本演示的闭环控制下，**28D 随机高斯幽灵噪声在 `action_in_proj` 中天然充当了类似 Input-Noise / Gaussian-Dropout 的隐式正则化器**。将其替换为确定性时间缩放球壳 $t\cdot C_g$ 虽然消除了梯度方差与训练误差，却同步移除了输入端随机扰动正则，导致策略对测试期随机初始流噪声更敏感（例如 `arm3` 在随机起点 ODE 下 `door-open` 丢掉 3 局跌至 `81.25%`，而在确定性零起点 `DIAG_Z0` 下立刻恢复至 `100.0%`、汇总回到 `53.12%` 与 `arm0` 持平）。
2. **止损结论**：`W2-13` 核心假设已被严格 CRN 3D 闭环实验正面证伪，按 `PLAYBOOK v4.0` 归档为 **`L0_FALSIFIED`**，不再继续调参或消耗 GPU 算力。
