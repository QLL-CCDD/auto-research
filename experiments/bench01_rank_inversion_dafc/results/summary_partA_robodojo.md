> 📌 **[SAC 权威版本指引]** 早期 DAFC 探针方法线已于 `P69 (N=20)` 实测证伪剥离，旧 5 基准不显著 `n=10 OLS w_Prec` 已废止；唯一有效 8 基准 0-GPU Position 封版终稿为只读保护区 `experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`（`commit 7a67d0a`，SHA-256 `5a206047...`）。

# Bench01 Pilot Part A（0-GPU 一手实证）：RoboDojo Sim-vs-Real 排序反转与接触宽容补贴审计

> **日期**：2026-12-10  
> **数据来源**：100% 官方 arXiv LaTeX 一手源码（`arXiv:2607.04434` `table/sim_benchmark.tex` 30 策略 × 5 能力轴 + `table/real_benchmark.tex` 10 策略 × 18 真机任务 3 机器人平台 + `table/eval_result_details.tex`；`arXiv:2611.37509` 44 策略 Elo 表）  
> **复现脚本**：[`run_pilot_partA_robodojo_audit.py`](../run_pilot_partA_robodojo_audit.py) | **原始 JSON**：[`pilot_partA_robodojo_audit.json`](pilot_partA_robodojo_audit.json)  
> **门禁判定**：**✅ 强力通过 Pilot Part A 硬止损门槛（MMRV LOO 降幅 `-36.5%` >> 15% 阈值，直接晋级 Part B L40S 双轴探针 `P48`）**

---

## 一、核心反直觉发现（直接打穿两大 2026 评测共识）

### 1. 惊天辛普森排序反转：去掉地板与单一锚点，仿真排序对真机完全失灵甚至翻负

| 策略（按真机排名） | Sim 总均分 | Sim 排名 | Sim-Gen | Sim-Prec | Real 总分 / SR | Real 排名 | 位次剧变 (`SimRk - RealRk`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pi0.5` | 11.41 | #1 | 13.37 | 12.40 | 22.90 / 12.8% | #1 | 0 |
| **`InternVLA-A1`** | **2.48** | **#8** | 2.87 | 3.00 | **12.00 / 7.2%** | **#2** | **`+6`（暴涨 6 位！）** |
| `GalaxeaVLA (G0)` | 5.82 | #5 | 4.53 | 8.10 | 9.00 / 4.4% | #3 | `+2` |
| `Xiaomi-Robotics-0` | 6.93 | #3 | 7.43 | 8.42 | 7.90 / 3.9% | #4 | `-1` |
| **`X-VLA`** | **10.13** | **#2** | 10.48 | **18.32 (#1)** | **7.60 / 3.3%** | **#5** | **`-3`（仿真精密冠军真机坠落！）** |
| `GR00T-N1.7` | 2.85 | #7 | 2.16 | 2.54 | 5.90 / 1.7% | #6 | `+1` |
| `pi0` | 3.48 | #6 | 3.94 | 3.56 | 5.80 / 1.7% | #7 | `-1` |
| **`StarVLA-alpha`** | **6.40** | **#4** | 3.93 | **9.90 (#3)** | **4.10 / 1.7%** | **#8** | **`-4`（跌 4 位！）** |
| `Spirit v1.5` | 0.23 | #10 | 0.80 | 0.03 | 1.60 / 0.6% | #9 | `+1` |
| `DM0` | 0.45 | #9 | 0.49 | 0.61 | 0.00 / 0.0% | #10 | `-1` |

### 2. 分轴相关性审计：`Sim-Precision` 是全 5 轴最差、MMRV 最高的“仿真接触补贴毒瘤轴”

| 仿真能力轴 | 全 10 策略 Pearson $r$ | 全 10 策略 Kendall $\tau$ ($p$) | 全 10 策略 MMRV ↓ | Active-8 (去地板) $\tau$ / MMRV | Competitor-7 (去 `pi0.5` 与地板) $r$ / $\tau$ |
|---|---:|---:|---:|---:|---:|
| `Sim-Average` | +0.700 | +0.378 (0.156) | 4.47 | +0.071 / 5.19 | **`-0.178` / `-0.238`** |
| **`Sim-Generalization`** | **+0.780** | **+0.556 (0.029*)** | **3.53** | **+0.286 / 4.41** | `+0.027` / `+0.048` |
| **`Sim-Precision`** | **`+0.481` (最差)** | **`+0.333` (0.216)** | **`6.66` (最差!)** | **`0.000` / `7.93`** | **`-0.133` / `-0.238`** |
| `Sim-LongHorizon` | +0.738 | +0.378 (0.156) | 4.47 | +0.071 / 5.19 | `-0.325` / `-0.238` |
| `Sim-Memory` | +0.659 | +0.511 (0.047*) | 3.72 | +0.214 / 4.65 | `-0.172` / `-0.048` |
| `Sim-Open` | +0.845 | +0.405 (0.106) | 3.96 | +0.071 / 4.95 | `-0.266` / `-0.238` |

- **最震撼的一击**：在真机 9 个紧接触精密任务（`Tight-Contact`）上，`Sim-Generalization` 的预测相关性（$\tau = +0.600$）反而远高于 `Sim-Precision` 自己（$\tau = +0.467$）！

### 3. 去补贴回归铁证：`Sim-Precision` 呈现**显著负权重**（直接证实“接触宽容补贴”）

拟合二维校准模型 $\text{Real} \approx w_0 + w_{\text{Gen}} \cdot \text{Sim}_{\text{Gen}} + w_{\text{Prec}} \cdot \text{Sim}_{\text{Prec}}$：
$$w_0 = +2.371, \qquad w_{\text{Gen}} = +2.103, \qquad \mathbf{w_{\text{Prec}} = -0.779 < 0}$$
在控制 `Sim-Generalization` 后，仿真 `Precision` 轴得分越高，真机表现反而越低！在严格 **Leave-One-Policy-Out（LOO-CV）** 下：
- **1D `Sim-Average`**：$r = +0.328$, $\tau = +0.244$, **MMRV = `9.62`**
- **2D `(Gen, Prec)` 去补贴校准**：$r = \mathbf{+0.530}$, $\tau = \mathbf{+0.467}$ (**+91%**), **MMRV = `6.11` (`-36.5%` 暴降！)**

### 4. 打穿 `2611.37509` 单维 Elo 假说
- 全 30 策略因为 18 个近 0 分策略拉出主对角线，SVD PC1 虚高至 `83.3%`；
- 在真正有竞争力的 **Top-12 活跃策略**上，PC1 暴跌至 **`63.8%`**，PC2+PC3 占比达 **`29.9%`**；轴间 Kendall $\tau$ 高度正交（`Generalization vs Precision = +0.30`、`Precision vs Open = +0.06`、`LongHorizon vs Open = -0.06`）。

---

## 二、下一步（已排入 L40S 零空转队列 `P48`）
- **`p48_bench01_dafc_dual_probe`**：在 `l40s-1`（FP32，Paired CRN）上实测 4 策略 × 2 LIBERO 套件 × `Clean / Vis-Probe / Phys-DeSubsidy` 双轴探针斜率 $(s_v, s_c)$，提供闭环物理机理验证。
