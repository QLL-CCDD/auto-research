> ⛔ **[SAC 法医冻结声明 (FALS-06/07/08/16, 2026-12-12)]**：本实验经代码级法医审计已归入 **`⛔ L0` 无效/玩具/特权或实测证伪冻结**，严禁作为有效结果引用，以下内容仅保留作反面复盘历史留档。

# WILD-08 多规模真实预训练模型主表（L40S 48GB 严格 FP32：`Qwen2.5-0.5B / 1.5B / 3B` × 24 组长程纠偏场景）

- **硬件与总耗时**：`NVIDIA L40S` · 总耗时 `160.6s` · 100% 原生 `SDPA / FlashAttention` 兼容 · 零额外显存

## 一、三规模注意力头时间稳定性两极分化 & 同 256-Token 显存预算早期记忆召回

| 预训练模型 | 峰值显存 (FP32) | 稳定头比例 (`>0.85`) | `Full KV (100%)` | `滑窗 256` | **`FlexiCache 256 (Ours)`** |
|---|---:|---:|---:|---:|---:|
| `/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master` | 1885.3 MB | **78.3%** (min 0.005) | 100.0% | 100.0% | **100.0%** |
| `/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master` | 10407.0 MB | **78.9%** (min 0.0) | 100.0% | 100.0% | **100.0%** |
| `/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master` | 17016.2 MB | **79.5%** (min 0.0) | 100.0% | 100.0% | **100.0%** |

## 二、SEKA 零额外显存 Key 谱纠偏跨规模曲线（24 场景均值 ± 标准差 & Paired 胜率）

| 模型 | `α=1.00 (无SEKA)` | `α=1.15` | **`α=1.25`** | **`α=1.40`** | `α=1.60` | `α=2.00` |
|---|---:|---:|---:|---:|---:|---:|
| `/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-0.5B-Instruct/snapshots/master` | 78.3% (0/24) | 80.8% (11/24) | 80.5% (14/24) | 64.6% (8/24) | 46.2% (3/24) | 39.2% (4/24) |
| `/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master` | 43.5% (0/24) | 43.1% (9/24) | 35.8% (7/24) | 36.1% (9/24) | 35.8% (7/24) | 25.8% (5/24) |
| `/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master` | 99.8% (0/24) | 42.1% (0/24) | 44.7% (0/24) | 52.7% (0/24) | 44.8% (0/24) | 42.9% (0/24) |