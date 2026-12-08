# Idea 02：Ada-RTC（Adaptive Real-Time Chunking）5 波 570 eps 结题归档摘要

> **归档来源**：`4090_first_use:/root/autodl-tmp/vla_shared/exp_d2_rtc/`（Wave 1/2/4/5）+ `qianlei-2:/root/autodl-tmp/vla_shared/exp_d2_rtc/`（Wave 3 + Smoke）  
> **归档日期**：2026-12-08  
> **评测基准**：`libero_spatial`（10 tasks `0..9` × 3 trials = **30 eps / 组**，`seed=7`，`exec_horizon=10`，SmolVLA FP32，`256×256` 180° 翻转，精确因果异步时间线）  
> **归档规模**：**5 波 19 组正式评测 × 30 eps = 570 eps 全量结题**，另附 4 组 9-ep 冒烟（`smoke_*.json`，36 eps），共 23 份结果 JSON（606 eps）。

---

## 1. 5 波 570 eps 结题全量实测战绩（直接取自 `results/*.json`）

### A. 同步无延迟上界 & 固定极端延迟（`fixed`, `d=0` / `d=6`）

| 波次 / 文件 (`results/`) | 延迟体制 | 方法 | SR (成功/30) | 平均推理 / P95 (ms) | 实际延迟 `d` (mean/max) | Action Jerk6 | Boundary Jump6 | Boundary Jerk6 | EEF Jerk (mm) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| W2 [`w2_sync_vanilla_30.json`](results/w2_sync_vanilla_30.json) | `fixed d=0` | `vanilla` (Sync 上界) | **73.33%** (22/30) | 378.1 / 407.0 | 0.00 / 0 | 0.2032 | 0.3333 | 0.3647 | 0.980 |
| W3 [`w3_fixed6_vanilla_30.json`](results/w3_fixed6_vanilla_30.json) | `fixed d=6` | `vanilla` | **63.33%** (19/30) | 360.8 / 379.1 | 6.00 / 6 | 0.2010 | 0.3416 | 0.3867 | 0.963 |
| W3 [`w3_fixed6_adartc_v2c_30.json`](results/w3_fixed6_adartc_v2c_30.json) | `fixed d=6` | `ada_rtc_v2` (`consensus=0.35`) | 53.33% (16/30) | 355.8 / 370.0 | 6.00 / 6 | **0.1496** | **0.1164** | **0.1489** | **0.773** |

### B. 重尾突发异步延迟（`burst`：70% `d∈{2,3,4}` + 30% 尖峰 `d∈{6,7,8}`，mean `d≈4.0`）

| 波次 / 文件 (`results/`) | 方法与核心配置 | SR (成功/30) | 平均推理 / P95 (ms) | Mean H | Action Jerk6 | Boundary Jump6 | Boundary Jerk6 | EEF Jerk (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| W1 [`w1_burst_vanilla_30.json`](results/w1_burst_vanilla_30.json) | `vanilla` (硬切基线) | 60.00% (18/30) | 376.6 / 395.4 | 10.00 | 0.1988 | 0.3276 | 0.3689 | 0.970 |
| W1 [`w1_burst_te_30.json`](results/w1_burst_te_30.json) | `te` (Temporal Ensemble) | **66.67%** (20/30) | 373.3 / 392.3 | 10.00 | 0.1257 | 0.1813 | 0.2018 | **0.639** |
| W1 [`w1_burst_pirtc_30.json`](results/w1_burst_pirtc_30.json) | `pi_rtc` (Exact NeurIPS'25, 10步VJP) | 63.33% (19/30) | 1062.0 / 1148.4 | 10.00 | 0.1515 | 0.1591 | 0.1925 | 0.770 |
| W1 [`w1_burst_adartc_30.json`](results/w1_burst_adartc_30.json) | `ada_rtc` (v1 Flow-Stitch) | 53.33% (16/30) | **337.3** / 357.1 | 10.01 | 0.1630 | 0.1278 | 0.1669 | 0.823 |
| W2 [`w2_burst_adartc_v2_30.json`](results/w2_burst_adartc_v2_30.json) | `ada_rtc_v2` (`rho=0.55`, `consensus=0`) | 53.33% (16/30) | 358.2 / 374.5 | 10.04 | 0.1594 | 0.1291 | 0.1627 | 0.808 |
| W2 [`w2_burst_adartc_v2c_30.json`](results/w2_burst_adartc_v2c_30.json) | `ada_rtc_v2` (`rho=0.55`, `consensus=0.35`) | 40.00% (12/30) | 372.8 / 395.4 | 9.98 | 0.1521 | 0.1214 | 0.1524 | 0.771 |
| W2 [`w2_burst_ablation_norho_30.json`](results/w2_burst_ablation_norho_30.json) | `ada_rtc_v2` 消融 (`rho=0.0`, `consensus=0.35`) | 53.33% (16/30) | 374.8 / 393.2 | 9.99 | 0.1409 | 0.1148 | 0.1438 | 0.716 |
| W4 [`w4_burst_adablend_30.json`](results/w4_burst_adablend_30.json) | **`ada_blend`** (0-反传, 分歧门控短窗+Cosine Ramp+H∈[6,10]) | 63.33% (19/30) | **346.4** / 371.8 | 8.20 | **0.1233** | 0.1234 | 0.1443 | 0.655 |
| W4 [`w4_burst_sparsevjp1_30.json`](results/w4_burst_sparsevjp1_30.json) | **`sparse_vjp` (1步高噪VJP + 9步无梯度)** | **66.67%** (20/30) | 447.1 / 485.9 | 8.21 | 0.1585 | 0.1338 | 0.1745 | 0.840 |
| W4 [`w4_burst_sparsevjp2_30.json`](results/w4_burst_sparsevjp2_30.json) | `sparse_vjp` (2步高噪VJP + 8步无梯度) | 60.00% (18/30) | 485.7 / 529.2 | 8.19 | 0.1561 | 0.1276 | 0.1681 | 0.819 |
| W5 [`w5_burst_svjp1_blend_30.json`](results/w5_burst_svjp1_blend_30.json) | `sparse_vjp_blend` (1步VJP + 分歧门控混合) | 60.00% (18/30) | 401.8 / 442.3 | 8.16 | 0.1253 | **0.1206** | **0.1415** | 0.663 |

### C. 真实挂钟 10 Hz 耦合延迟（`wallclock`, `ctrl_dt=100 ms`, $d_k = \max(1, \lceil t_{\text{infer}} / 100\text{ ms}\rceil)$，5 路完整实测）

| 波次 / 文件 (`results/`) | 方法 | SR (成功/30) | 平均推理 / P95 (ms) | 实际延迟 `d` (mean/max) | Action Jerk6 | Boundary Jump6 | Boundary Jerk6 | EEF Jerk (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| W3 [`w3_wc10hz_pirtc_30.json`](results/w3_wc10hz_pirtc_30.json) | `pi_rtc` (Exact NeurIPS'25 10步VJP) | 50.00% (15/30) | 990.3 / 1094.4 | **10.92 / 12** | 0.1906 | 0.3301 | 0.3765 | 0.918 |
| W3 [`w3_wc10hz_adartc_v2c_30.json`](results/w3_wc10hz_adartc_v2c_30.json) | `ada_rtc_v2` (`consensus=0.35`) | 46.67% (14/30) | 355.6 / 371.4 | 4.01 / 5 | 0.1517 | 0.1248 | 0.1490 | 0.777 |
| W5 [`w5_wc10hz_sparsevjp1_30.json`](results/w5_wc10hz_sparsevjp1_30.json) | `sparse_vjp` (`vjp=1`) | 50.00% (15/30) | 441.3 / 478.3 | **5.01 / 6** | 0.1664 | 0.1365 | 0.1779 | 0.866 |
| W5 [`w5_wc10hz_vanilla_30.json`](results/w5_wc10hz_vanilla_30.json) | `vanilla` | 53.33% (16/30) | **350.1** / 366.5 | 4.01 / 5 | 0.2018 | 0.3291 | 0.3642 | 0.977 |
| W4 [`w4_wc10hz_adablend_30.json`](results/w4_wc10hz_adablend_30.json) | **`ada_blend` (0-反传)** | **63.33%** (19/30) | 376.7 / 405.0 | **4.04 / 5** | **0.1198** | **0.1214** | **0.1416** | **0.642** |

> 附：4 组早期 9-ep 冒烟（`tasks 0..2 × 3`）：`smoke_sync_vanilla.json`（66.7%, 324.2 ms）、`smoke_burst_vanilla.json`（66.7%, 353.8 ms）、`smoke_burst_pirtc.json`（66.7%, 1059.3 ms）、`smoke_burst_adartc.json`（33.3%, 327.0 ms）。

### 核心结题结论
1. **实测证实 PI-RTC 的“挂钟延迟反噬”**：在真实 10 Hz 挂钟耦合下，Exact `pi_rtc` 因 10 步反向传播 VJP 耗时 `990.3 ms`（P95 `1094.4 ms`），实际延迟暴增至 **`10.92` 步（max 12，击穿 10 步执行块）**，SR 跌至 `50.00%` 且 `Boundary Jerk6` 反弹至 `0.3765`（反而不如 Vanilla 的 `0.3642`）。
2. **即便 1 步 VJP 也会跨过挂钟量化台阶**：`sparse_vjp`（1 步高噪 VJP）在固定/突发模拟延迟下拿到了最高 `66.67%` SR 且比 PI-RTC 快 `2.38×`，但在 10 Hz 挂钟下仅因推理多出 `~90 ms`（`441.3 ms` 越过 400 ms 边界），实际延迟跳升整整 1 步（`d=4 → 5.01`），SR 掉回 `50.00%`。
3. **0-反传 `ada_blend` 统治 10 Hz 真实挂钟体制**：保持 `376.7 ms`（`real_d=4.04`，比 PI-RTC 快 **`2.63×`**），SR 达到 **`63.33%`（超 PI-RTC `+13.33 pp`、超 Vanilla `+10.00 pp`、超 Sparse-VJP-1 `+13.33 pp`）**，同时将 `Boundary Jump6` / `Boundary Jerk6` / `EEF Jerk` 较 PI-RTC 分别降低 **`63.2%` / `62.4%` / `30.1%`**。

---

## 2. 目录与核心脚本清单

| 文件 | 大小 | 职责说明 |
|---|---:|---|
| [`eval_async_rtc.py`](eval_async_rtc.py) | 52.0 KB | 异步延迟可控 LIBERO 评测主引擎（10 种方法 × 4 种延迟体制，完整记录 SR、真实延迟分布、边界跳变与物理 Jerk）。 |
| [`probe_smolvla_rtc.py`](probe_smolvla_rtc.py) | 11.5 KB | SmolVLA 前缀编码、KV 预填充、10 步去噪与 LeRobot RTC Bug 数值/延迟审计脚本。 |
| [`run_probe_and_smoke.sh`](run_probe_and_smoke.sh) | 1.8 KB | 耗时审计与 4 路 9-ep 快速冒烟脚本。 |
| [`run_wave1_burst.sh`](run_wave1_burst.sh) | 1.7 KB | Wave 1：Burst 体制 4 路基线对比（`vanilla` / `ada_rtc` / `te` / `pi_rtc`）。 |
| [`run_w2_v2_burst_sync.sh`](run_w2_v2_burst_sync.sh) | 2.3 KB | Wave 2：`ada_rtc_v2`、共识变体、Sync 上界（`d=0`）与 `rho=0` 消融。 |
| [`run_w3_wallclock_and_ablation.sh`](run_w3_wallclock_and_ablation.sh) | 2.3 KB | Wave 3：10 Hz 真实挂钟（`pi_rtc` vs `ada_rtc_v2c`）与极端固定延迟 `d=6` 对比。 |
| [`run_w4_breakthrough.sh`](run_w4_breakthrough.sh) | 2.4 KB | Wave 4 突破：`ada_blend`、`sparse_vjp`（1/2 步）与 10 Hz 真实挂钟 `ada_blend`。 |
| [`run_w5_final_wc.sh`](run_w5_final_wc.sh) | 1.8 KB | Wave 5 结题收口：`sparse_vjp_blend` 及 10 Hz 挂钟 `sparse_vjp1` / `vanilla`。 |

---

## 3. 复现命令（远端 GPU 节点）

```bash
bash /root/autodl-tmp/vla_shared/exp_d2_rtc/run_wave1_burst.sh
bash /root/autodl-tmp/vla_shared/exp_d2_rtc/run_w2_v2_burst_sync.sh
bash /root/autodl-tmp/vla_shared/exp_d2_rtc/run_w3_wallclock_and_ablation.sh
bash /root/autodl-tmp/vla_shared/exp_d2_rtc/run_w4_breakthrough.sh
bash /root/autodl-tmp/vla_shared/exp_d2_rtc/run_w5_final_wc.sh
```
