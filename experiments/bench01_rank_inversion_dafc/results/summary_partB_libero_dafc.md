> 📌 **[SAC 权威版本指引]** 早期 DAFC 探针方法线已于 `P69 (N=20)` 实测证伪剥离，旧 5 基准不显著 `n=10 OLS w_Prec` 已废止；唯一有效 8 基准 0-GPU Position 封版终稿为只读保护区 `experiments/bench01_rank_inversion_dafc/manuscript_icml2027_position/main.pdf`（`commit 7a67d0a`，SHA-256 `5a206047...`）。

# Bench01 Pilot Part B（L40S 实测）：LIBERO 4 策略双轴视觉/去接触补贴探针

> **日期**：2026-12-11  
> **执行节点**：`l40s-1`（`P48`，strict FP32 Paired CRN，耗时 `3862.7s` ≈ `1.07 卡时`，4 策略 × 2 套件 × 3 探针 × 20 eps = **480 eps**）  
> **原始数据**：[`pilot_partB_dafc_dual_probe.json`](pilot_partB_dafc_dual_probe.json) | **脚本**：[`run_pilot_partB_dafc_l40s.py`](../run_pilot_partB_dafc_l40s.py)

## 一、双轴探针完整战绩表

| 策略 | 套件 | `Clean` SR | `Vis-Probe` SR (`s_v`) | `Phys-DeSubsidy` SR (`s_c`) | 核心现象 |
|---|---|---:|---:|---:|---|
| `smolvla_k10` | `libero_spatial` | 45.0% | 50.0% (`-5.0`) | **60.0%** (`-15.0`) | 低 Clean 但对物理去补贴免疫 |
| **`smolvla_k1_mean8`** | `libero_spatial` | **80.0%** | 65.0% (`+15.0`) | **60.0%** (`+20.0`) | **Clean 领先 +35 pp，去补贴后瞬间抹平归零（60% vs 60%）！** |
| `smolvla_k10` | `libero_object` | 90.0% | 85.0% (`+5.0`) | 85.0% (`+5.0`) | 视觉与物理均低敏感 |
| `smolvla_k1_mean8` | `libero_object` | **95.0%** | 80.0% (`+15.0`) | 90.0% (`+5.0`) | 视觉脆性 $s_v$ 为 `k10` 的 **3×**（`+15` vs `+5`） |
| `pi05_k10` | `libero_spatial` | 90.0% | 100.0% (`-10.0`) | 85.0% (`+5.0`) | 强基座在低 $\kappa$ 任务上极度稳健 |
| `pi05_k1_zero` | `libero_spatial` | 90.0% | 95.0% (`-5.0`) | 90.0% (`0.0`) | 确定性 1 步比 10 步物理更稳 |
| `pi05_k10` | `libero_object` | 100.0% | 100.0% (`0.0`) | 95.0% (`+5.0`) | 宽容差抓放（低 $\kappa$）饱和，仅掉 5% |
| `pi05_k1_zero` | `libero_object` | 100.0% | 100.0% (`0.0`) | 95.0% (`+5.0`) | 同上 |

## 二、物理洞察（直接连接 Part A 真机反转与相变定理 $\kappa^*$）
1. **同架构策略间确实存在巨大的接触补贴分化**：在 `libero_spatial` 上，`smolvla_k1_mean8` 在标称仿真靠平均期望轨迹高于 `smolvla_k10` `+35.0 pp`（`80% vs 45%`），但在降低摩擦至 `0.45×` + 收紧刚度 + 1 步延迟的去补贴探针下暴跌 `-20.0 pp`，直接与 `smolvla_k10` 持平（`60% vs 60%`）！
2. **印证相变阈值 $\kappa^*$**：LIBERO 本身属于宽容差抓取（$\kappa_{\text{LIBERO}} \ll \kappa^*$），因此强基座 `Pi0.5` 即使在 `0.45×` 摩擦下仍高达 `95%`，解释了为何仅在 LIBERO 上几乎看不到头部策略反转，而一旦切到紧容差精密接触任务（如 Part A 的 `RoboDojo Precision` 真机榜或下一步的 3D `RoboMimic NutAssemblySquare`）即爆发剧烈的排序反转！
