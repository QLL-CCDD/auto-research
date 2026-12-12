> 📌 **[SAC 权威版本指引]** 早期 DAFC 探针方法线已于 `P69 (N=20)` 实测证伪剥离，旧 5 基准不显著 `n=10 OLS w_Prec` 已废止；唯一有效 8 基准 0-GPU Position 封版终稿为只读保护区 `experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`（`commit 7a67d0a`，SHA-256 `5a206047...`）。

# Bench01 Stage 2（0-GPU 全量实证）：跨 5 大权威具身基准的评测幻觉、排序反转与去补贴校准审计

> **日期**：2026-12-11  
> **数据来源**：100% 官方 arXiv LaTeX 一手原始表（零二手估算）  
> **脚本与 JSON**：[`run_stage2_five_bench_audit.py`](../run_stage2_five_bench_audit.py) | [`stage2_five_bench_audit.json`](stage2_five_bench_audit.json)

## 一、跨 5 大权威基准核心发现总览表（论文 Table 1 骨架）

| 基准 / 审计论文 | 官方声称的乐观相关性 | 法医级真实诊断（去地板 / 竞争区 / 轴拆解） | 暴露的系统性评测幻觉 |
|---|---|---|---|
| **RoboDojo** (`2607.04434`)<br>*30 策略 Sim × 10 策略 18 真机* | `Sim-Avg` vs `Real`: $r=+0.700$ | • `Active-8` (去 0 分地板): $\tau = \mathbf{+0.071}$, **`Sim-Prec` $\tau = 0.000$ (`MMRV 7.93`)**<br>• `Competitor-7` (去 `pi0.5`): **`Sim-Avg` & `Sim-Prec` 翻负 $\tau = -0.238$**<br>• 偏回归权重 **$w_{\text{Prec}} = -0.779 < 0$**（越刷仿真 Precision，真机越差！） | **接触宽容补贴 + 地板虚撑反转** |
| **SimplerEnv** (`2405.05941`)<br>*Google Robot 6 策略 × 5 任务* | `VM` 均值 $r=+0.911$, $\tau=+0.806$ | • `VA` 去 2 个弱地板 (`Top-4`): $r: +0.665 \to \mathbf{+0.202}$, $\tau: +0.557 \to \mathbf{+0.163}$<br>• `VM` 在 `Pick Coke Can` `Top-4`: **$\tau: +0.600 \to \mathbf{0.000}$**；接触任务 `Close Drawer` `Top-4`: **$\tau: +0.600 \to \mathbf{+0.333}$** | **地板策略虚撑相关 + 视觉对齐难治接触反转** |
| **VISER** (`2605.06311`)<br>*PBR 视觉逼真基准* | 平均 Pearson $r \approx 0.92$ (`Octo 0.999`, `OpenVLA 0.850`) | • **跨策略真机排名对数 = `0`**（全为单策略跨任务！）<br>• `Octo` 4 任务仅 2 档仿真值 (`0.2` vs `0.5`) 强拉直线<br>• `OpenVLA` 去低分任务看 `Top-3`: **反转为 $r=-0.500, \tau=-0.333$** | **单策略任务跨度伪相关（非策略选型相关性）** |
| **Sim-Real Recipe** (`2606.10366`)<br>*3 仿真器 × 5 VLA × 1,115 真机* | REALM 均值 $\rho=+0.700$ | • 真机敏感度剖面：**`Behavior = 1.000` vs `Vision = 0.008`（125× 主导比！）**<br>• `SIMPLER` 把 Vision 敏感度夸大 **67.5×** (`0.540`) 且完全缺失 Behavior 轴<br>• `VLA-Arena` Vision 轴排名 $\tau = 0.00$ | **视觉敏感度被系统性高估、物理/行为轴主导真机** |
| **Meta-Analysis** (`2611.37509`)<br>*44 策略单维 Elo* | 单维标量 Elo 统一 4 基准 | • RoboDojo Top-12 活跃策略 SVD: PC1 仅 **`63.8%`**（PC2+PC3 占 `29.9%`）<br>• 轴间 Kendall $\tau$: `Gen vs Prec = +0.30`, `Prec vs Open = +0.06`, `LH vs Open = -0.06` | **单维标量坍缩导致跨基准/真机投影反转** |

## 二、去补贴校准机理注记（已采纳 SAC 统计审计意见）与 P48 / P69 衔接
1. **RoboDojo (`n=10`) 严格统计口径说明**：在仅 10 条策略的小样本上，2D `(Gen, Prec)` 有参回归 LOO-CV 虽较 1D 有参 Ridge LOO 显著降 MMRV（`9.62 → 6.11, -36.5%`）且偏回归系数 $w_{\text{Prec}}=-0.779 < 0$ 直接暴露“接触宽容补贴”机理，但因小样本参数拟合方差，其 MMRV 仍高于零参数直接排序的 `Sim-Average (4.47)` / `Sim-Generalization (3.53)`。因此 Part A 严格定位为**跨 5 大基准评测幻觉与接触补贴负权重机理实证**；主方法的严格校准增益检验已升级至 **`P69`（$N=20$ 策略池，零真机锚点/零拟合参数 `DAFC-ZeroParam` 正面对决零参数原始仿真 + 嵌套无泄漏 LOO + Paired Bootstrap 95% CI）**。
2. **`P48` LIBERO 480 eps FP32 双轴探针**：`smolvla_k1_mean8` 在 `libero_spatial` 标称领先 `k10` `+35.0 pp` (`80% vs 45%`)，在 `0.45×摩擦+刚度收紧+1步延迟` 去补贴探针下暴跌 `-20.0 pp` 瞬间归零打平 (`60% vs 60%`)；而强基座 `Pi0.5` 在低接触敏感度 LIBERO 上仍保持 `95%`，印证相变阈值 $\kappa(T) \gtrless \kappa^*$。
3. **当前排队闭环验证（`P69` 热升级版）**：真实 3D 7-DoF MuJoCo Franka Panda `Lift`（低 $\kappa$）→ `Can`（中 $\kappa$）→ `NutAssemblySquare`（高 $\kappa$），**20 条跨架构 3D 策略 × 4 物理环境**，检验零参数 DAFC 在高 $\kappa$ 任务上是否显著高于零参数 `sim_forgiving` 与 `sim_vis_only`。
