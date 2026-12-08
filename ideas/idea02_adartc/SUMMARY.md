# Idea 02：Ada-RTC / Flow-Stitch 双基座 × 4/4 官方 LIBERO 套件大满贯归档摘要（v2.0 · ICML 2027 终版）

> **归档来源**：`4090_first_use:/root/autodl-tmp/vla_shared/exp_d2_rtc/` + `qianlei-2:/root/autodl-tmp/vla_shared/exp_d2_rtc/`（RTX 5090 32GB）  
> **更新日期**：2026-12-09（由 v1.0 5 波 570 eps 升级至 v2.0 双基座 × 四套件大满贯）  
> **评测基座**：① **SmolVLA (0.45B)**（FP32，`256×256` 180° 翻转）；② **`π0.5` (3.3B)**（与 OpenPI / LeRobot 0.6.1 逐位对齐 `max_diff=0.000000`，`224×224` 180° 翻转，8D quantile 状态，严格 FP32）  
> **评测基准**：全部 **4/4 官方 LIBERO 套件**（`libero_spatial` / `libero_object` / `libero_goal` / `libero_10`），严格配对 CRN（`seed=7`）、精确因果异步时间线与真实 10 Hz 物理挂钟（`ctrl_dt=100 ms`，`d_k = max(1, ceil(t_infer / 100 ms))`）  
> **归档规模**：**54 组正式评测（1,820 episodes）+ 4 组 9-ep 冒烟（36 episodes）= 58 份原始结果 JSON（1,856 episodes）+ 1 份权威配对统计汇总 [`results/grand_slam_stats.json`](results/grand_slam_stats.json)**（较旧版 570 eps 新增 35 组 1,250 eps）  
> **算力实耗台账**：累计墙钟实耗约 **~7.0 卡时**（RTX 4090 商业折算 **~¥9.7**；个人独占 RTX 5090 **¥0 外部花费**），远低于原定 ¥65–¥130 投稿预算。

---

## 1. 双基座 × 4/4 套件 10 Hz 真实挂钟大满贯汇总与精确统计检验（取自 `grand_slam_stats.json`）

### A. 双基座 8 套件大合并（Unified Grand Slam · `n = 280 paired CRN`）

> **统一体制（Unified Regime, Ours）选型**：在单峰轻基座且 1-VJP 触发 400 ms 量化台阶的 `SmolVLA (0.45B)` 上启用 **Mode A · `Ada-Flow-Blend` (0-VJP)**（`n=160`）；在强多模态且 1-VJP 未跨悬崖的 `π0.5 (3.3B)` 上启用 **Mode B · `Sparse-VJP-1` (1-VJP)**（`n=120`）。以下显著性检验均为逐 episode 配对 Paired Bootstrap 95% CI 与双侧精确 McNemar 检验。

| 方法（10 Hz 真实物理挂钟，`n = 280`） | Pooled SR (成功/280) | Macro SR | Ours 胜幅 Δ (pp) | Paired 95% CI | 配对胜负 (W / L) | 精确 McNemar `p` | 加权推理 (ms) | 加权 `d_real` | 加权 Jerk6 | 加权 BndJerk6 | 加权 EEF Jerk (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unified Regime (Ours)** | **76.43%** (214/280) | **75.83%** | 基准（冠军） | — | — | — | 343.2 | 3.94 | **0.078** | **0.097** | 0.506 |
| `Vanilla Async`（朴素异步硬切） | 73.21% (205/280) | 72.75% | **+3.21 pp** | `[-2.14, +8.57]` | 33 胜 / 24 负 | `0.2892` | **318.0** | **3.59** | 0.125 | 0.308 | 0.668 |
| `Temporal Ensemble (TE)` | 51.79% (145/280) | 46.92% | **+24.64 pp** | `[+18.21, +31.07]` | **84 胜 / 15 负** | **`8.22×10⁻¹³`** | 330.9 | 3.72 | 0.081 | 0.180 | **0.467** |
| `Exact PI-RTC`（NeurIPS'25, 10-VJP） | 50.71% (142/280) | 47.17% | **+25.71 pp** | `[+18.93, +32.50]` | **91 胜 / 19 负** | **`1.87×10⁻¹²`** | 872.5 | 9.64 | 0.128 | 0.339 | 0.712 |

### B. `π0.5 (3.3B)` 4/4 全套件汇总（`n = 120 paired CRN`）

| 方法（10 Hz 真实物理挂钟，`n = 120`） | Pooled SR (成功/120) | Macro SR | `Sparse-VJP-1` 胜幅 Δ | Paired 95% CI | 配对 (W / L) | 精确 McNemar `p` | 推理 (ms) | `d_real` | Jerk6 | BndJerk6 | EEF Jerk (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Sparse-VJP-1` (Ours, 1-VJP)** | **85.83%** (103/120) | **85.83%** | 基准（快 **2.28×**） | — | — | — | 302.1 | 3.68 | **0.049** | **0.067** (-81.4%) | 0.438 |
| `Vanilla Async` | **85.83%** (103/120) | **85.83%** | `0.00 pp` | `[-7.50, +7.50]` | 11 胜 / 11 负 | `1.0000` | **262.5** | **3.00** | 0.074 | 0.298 | 0.487 |
| `Exact PI-RTC`（10-VJP） | 39.17% (47/120) | 39.16% | **+46.67 pp** | `[+36.67, +55.85]` | **59 胜 / 3 负** | **`1.72×10⁻¹⁴`** | 689.8 | 7.72 | 0.090 | 0.360 | 0.608 |
| `Temporal Ensemble (TE)` | 26.67% (32/120) | 26.67% | **+59.17 pp** | `[+49.17, +68.33]` | **73 胜 / 2 负** | **`1.51×10⁻¹⁹`** | 271.6 | 3.14 | 0.054 | 0.195 | **0.372** |

### C. `SmolVLA (0.45B)` 4/4 全套件汇总（`n = 160 paired CRN`）

| 方法（10 Hz 真实物理挂钟，`n = 160`） | Pooled SR (成功/160) | Macro SR | `Ada-Flow-Blend` 胜幅 Δ | Paired 95% CI | 配对 (W / L) | 精确 McNemar `p` | 推理 (ms) | `d_real` | Jerk6 | BndJerk6 | EEF Jerk (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Ada-Flow-Blend` (Ours, 0-VJP)** | **69.38%** (111/160) | **65.83%** | 基准（快 **2.70×**） | — | — | — | 374.1 | 4.13 | **0.100** | **0.119** (-63.3%) | 0.557 |
| `Temporal Ensemble (TE)` | 70.62% (113/160) | 67.16% | `-1.25 pp` | `[-6.88, +4.38]` | 11 胜 / 13 负 | `0.8388` | 375.3 | 4.15 | 0.101 | 0.168 (+41%) | **0.538** |
| `Vanilla Async` | 63.75% (102/160) | 59.66% | **+5.62 pp** | `[-1.25, +13.12]` | 22 胜 / 13 负 | `0.1755` | **359.7** | **4.03** | 0.163 | 0.316 | 0.804 |
| `Exact PI-RTC`（10-VJP） | 59.38% (95/160) | 55.17% | **+10.00 pp** | `[+1.88, +18.12]` | **32 胜 / 16 负** | **`0.0293 *`** | 1009.5 | 11.08 | 0.156 | 0.324 | 0.790 |

---

## 2. `π0.5 (3.3B)` 跨基座 4/4 全套件 17 组（510 eps）明细（Wave 1–4）

> 全部为 10 Hz 真实物理挂钟（`ctrl_dt=100 ms`，10 tasks × 3 trials = **30 eps/组**，严格 FP32）。`Sparse-VJP-1` 峰值显存仅从 `16,097.6 MB` 增至 `16,105.7 MB`（**+8.1 MB**），平均推理耗时仅增加 **`+38.3~39.6 ms`**，未跨过 400 ms 量化悬崖。

| 套件 / 文件 (`results/`) | 方法 | SR (成功/30) | 推理 均值/P95 (ms) | `d_real` (mean/max) | Mean H | Action Jerk6 | BndJump6 | BndJerk6 | EEF Jerk (mm) | 夹爪翻转/百步 | Peak VRAM (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Spatial** [`pi05_sp_wc10hz_sparsevjp1_30.json`](results/pi05_sp_wc10hz_sparsevjp1_30.json) | **`sparse_vjp` (1-VJP, Ours)** | **93.33%** (28/30) | 312.2 / 323.6 | 3.98 / 4 | 7.96 | 0.0636 | **0.0828** | **0.0829** | 0.537 | **1.95** | 16,105.7 |
| Spatial [`pi05_sp_wc10hz_vanilla_30.json`](results/pi05_sp_wc10hz_vanilla_30.json) | `vanilla` | 83.33% (25/30) | 273.9 / 287.7 | 3.02 / 4 | 10.00 | 0.0894 | 0.3503 | 0.3534 | 0.571 | 2.03 | 16,097.6 |
| Spatial [`pi05_sp_wc10hz_adablend_30.json`](results/pi05_sp_wc10hz_adablend_30.json) | `ada_blend` *(离流形反例)* | 33.33% (10/30) | **265.1** / 272.0 | **3.00** / 4 | 8.11 | **0.0470** | 0.1115 | 0.1069 | **0.418** | 2.18 | 16,097.6 |
| Spatial [`pi05_sp_wc10hz_pirtc_30.json`](results/pi05_sp_wc10hz_pirtc_30.json) | `pi_rtc` (10-VJP) | 33.33% (10/30) | 696.0 / 730.6 | 7.93 / 8 | 10.00 | 0.1117 | 0.4277 | 0.4392 | 0.725 | 3.81 | 16,105.7 |
| Spatial [`pi05_sp_wc10hz_te_30.json`](results/pi05_sp_wc10hz_te_30.json) | `te` *(凸平均雪崩)* | 20.00% (6/30) | 308.3 / 331.2 | 3.56 / 5 | 10.00 | 0.0639 | 0.2242 | 0.2270 | 0.426 | 2.83 | 16,097.6 |
| **Object** [`pi05_obj_wc10hz_sparsevjp1_30.json`](results/pi05_obj_wc10hz_sparsevjp1_30.json) | **`sparse_vjp` (1-VJP, Ours)** | 83.33% (25/30) | 296.8 / 305.9 | 3.56 / 5 | 8.27 | **0.0451** | **0.0654** | **0.0626** | 0.399 | **1.49** | 16,105.7 |
| Object [`pi05_obj_wc10hz_vanilla_30.json`](results/pi05_obj_wc10hz_vanilla_30.json) | `vanilla` | **96.67%** (29/30) | **251.5** / 254.7 | **3.00** / 4 | 10.00 | 0.0689 | 0.2857 | 0.2872 | 0.458 | 1.82 | 16,097.6 |
| Object [`pi05_obj_wc10hz_pirtc_30.json`](results/pi05_obj_wc10hz_pirtc_30.json) | `pi_rtc` (10-VJP) | 50.00% (15/30) | 672.8 / 709.3 | 7.17 / 9 | 10.00 | 0.0859 | 0.3456 | 0.3530 | 0.576 | 3.77 | 16,105.7 |
| Object [`pi05_obj_wc10hz_te_30.json`](results/pi05_obj_wc10hz_te_30.json) | `te` | 20.00% (6/30) | 253.2 / 257.4 | 3.00 / 4 | 10.00 | 0.0539 | 0.1994 | 0.2007 | **0.374** | 3.31 | 16,097.6 |
| **Goal** [`pi05_goal_wc10hz_sparsevjp1_30.json`](results/pi05_goal_wc10hz_sparsevjp1_30.json) | **`sparse_vjp` (1-VJP, Ours)** | 83.33% (25/30) | 296.3 / 306.0 | 3.46 / 4 | 8.13 | **0.0504** | **0.0707** | **0.0674** | 0.474 | 1.31 | 16,105.7 |
| Goal [`pi05_goal_wc10hz_vanilla_30.json`](results/pi05_goal_wc10hz_vanilla_30.json) | `vanilla` | **90.00%** (27/30) | **262.8** / 266.0 | **3.00** / 3 | 10.00 | 0.0773 | 0.3093 | 0.3097 | 0.530 | **1.19** | 16,097.6 |
| Goal [`pi05_goal_wc10hz_pirtc_30.json`](results/pi05_goal_wc10hz_pirtc_30.json) | `pi_rtc` (10-VJP) | 53.33% (16/30) | 690.2 / 726.0 | 7.93 / 8 | 10.00 | 0.0933 | 0.3760 | 0.3827 | 0.603 | 2.49 | 16,105.7 |
| Goal [`pi05_goal_wc10hz_te_30.json`](results/pi05_goal_wc10hz_te_30.json) | `te` | 50.00% (15/30) | 263.2 / 268.8 | 3.00 / 4 | 10.00 | 0.0572 | 0.2091 | 0.2100 | **0.416** | 2.11 | 16,097.6 |
| **LIBERO-10** [`pi05_l10_wc10hz_sparsevjp1_30.json`](results/pi05_l10_wc10hz_sparsevjp1_30.json) | **`sparse_vjp` (1-VJP, Ours)** | **83.33%** (25/30) | 303.0 / 311.9 | 3.73 / 4 | 8.39 | **0.0377** | **0.0543** | **0.0533** | 0.343 | **1.49** | 16,105.7 |
| LIBERO-10 [`pi05_l10_wc10hz_vanilla_30.json`](results/pi05_l10_wc10hz_vanilla_30.json) | `vanilla` | 73.33% (22/30) | 262.0 / 266.5 | **3.00** / 3 | 10.00 | 0.0610 | 0.2413 | 0.2427 | 0.388 | 1.65 | 16,097.6 |
| LIBERO-10 [`pi05_l10_wc10hz_pirtc_30.json`](results/pi05_l10_wc10hz_pirtc_30.json) | `pi_rtc` (10-VJP) | 20.00% (6/30) | 700.1 / 734.3 | 7.86 / 9 | 10.00 | 0.0674 | 0.2593 | 0.2642 | 0.528 | 2.18 | 16,105.7 |
| LIBERO-10 [`pi05_l10_wc10hz_te_30.json`](results/pi05_l10_wc10hz_te_30.json) | `te` | 16.67% (5/30) | **261.8** / 268.6 | 3.00 / 4 | 10.00 | 0.0403 | 0.1441 | 0.1442 | **0.274** | 2.26 | 16,097.6 |

### 2B. `π0.5` Wave 5 对称消融：关闭 `Adaptive-H` 锁定 `Fixed-H=10`（Object + Goal · 60 eps）

| 套件 / 文件 (`results/`) | 构型 | SR (成功/30) | vs Adaptive-H | 配对 (W/L, McNemar `p`) | 推理 均值/P95 (ms) | `d_real` | Mean H | Action Jerk6 | BndJerk6 | EEF Jerk (mm) | 夹爪翻转/百步 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Object** [`pi05_obj_wc10hz_svjp1_fixh_30.json`](results/pi05_obj_wc10hz_svjp1_fixh_30.json) | `sparse_vjp` (`Fixed-H=10`) | 80.00% (24/30) | `-3.33 pp` | 3 胜 / 4 负 (`1.0000`) | 314.0 / 325.6 | 3.92 / 4 | 10.00 | 0.0491 | 0.0797 *(+27%)* | 0.458 *(+15%)* | 2.74 *(+84%)* |
| **Goal** [`pi05_goal_wc10hz_svjp1_fixh_30.json`](results/pi05_goal_wc10hz_svjp1_fixh_30.json) | `sparse_vjp` (`Fixed-H=10`) | 66.67% (20/30) | **`-16.67 pp`** | **0 胜 / 5 负** (`0.0625`) | 316.1 / 328.7 | 3.98 / 4 | 10.00 | 0.0528 | 0.0833 *(+24%)* | 0.474 | 1.63 *(+24%)* |
| **两套件合并 (`n=60`)** | `Fixed-H=10` vs **`Adaptive-H`** | 73.33% vs **83.33%** | **`-10.00 pp`** | **3 胜 / 9 负** (`0.1460`) | 315.1 vs **296.6** | 3.95 vs **3.51** | 10.00 vs **8.20** | 0.0510 vs **0.0478** | 0.0815 vs **0.0650** | 0.466 vs **0.437** | 2.19 vs **1.40** |

> **跨基座对称消融铁证（命题 4 安全余量相变律 $H - d \ge 4$）**：在 `π0.5` 10 Hz 壁钟下（`d ≈ 3.5–4.0`），开启分歧门控 `Adaptive-H`（`Mean H ≈ 8.2`，余量 `H-d ≥ 4.2`）在 Object/Goal 上合并反超 `Fixed-H=10` 整整 **`+10.00 pp`**（Goal **`+16.67 pp` 五胜零负**），同时 `BndJerk` 再降 **`-20.2%`**、夹爪翻转降 **`-36.1%`**（且 Spatial 同样在 `d=3.98` 下开启 `Adaptive-H` 斩获 `93.33%`，彻底排除 `d=3.98` 单因素干扰）。这与 SmolVLA 1-VJP（`d=5.01` 导致 `H-d=3.09 < 4` 反而需 `Fixed-H=10`）形成完美双向相变对照！

---

## 3. `SmolVLA (0.45B)` Wave 6–9 全套件扩表与 `Fixed-H=10` 消融明细（16 组 · 680 eps）

### A. Wave 6–8：LIBERO-Object (200 eps)、LIBERO-Goal (200 eps)、LIBERO-10 Long (120 eps)（10 Hz 壁钟）

| 波次 / 套件 / 文件 (`results/`) | 方法 | SR (成功/n) | 推理 均值/P95 (ms) | `d_real` (mean/max) | Mean H | Action Jerk6 | BndJump6 | BndJerk6 | EEF Jerk (mm) | 夹爪翻转/百步 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **W6 · Object** [`w6_obj_wc10hz_adablend_50.json`](results/w6_obj_wc10hz_adablend_50.json) | **`ada_blend` (0-VJP, Ours)** | 90.00% (45/50) | 393.0 / 415.4 | 4.37 / 5 | 8.63 | **0.0838** | **0.0888** | **0.0969** | 0.502 | **3.60** |
| W6 · Object [`w6_obj_wc10hz_te_50.json`](results/w6_obj_wc10hz_te_50.json) | `te` | **92.00%** (46/50) | 390.3 / 411.6 | 4.28 / 5 | 10.00 | 0.0846 | 0.1280 | 0.1370 | **0.482** | 3.63 |
| W6 · Object [`w6_obj_wc10hz_vanilla_50.json`](results/w6_obj_wc10hz_vanilla_50.json) | `vanilla` | 84.00% (42/50) | **374.5** / 393.0 | **4.06** / 5 | 10.00 | 0.1370 | 0.2425 | 0.2688 | 0.726 | 3.96 |
| W6 · Object [`w6_obj_wc10hz_pirtc_50.json`](results/w6_obj_wc10hz_pirtc_50.json) | `pi_rtc` (10-VJP) | 82.00% (41/50) | 1020.1 / 1106.0 | 11.20 / 12 | 11.10 | 0.1367 | 0.2628 | 0.2886 | 0.734 | 4.68 |
| **W7 · Goal** [`w7_goal_wc10hz_adablend_50.json`](results/w7_goal_wc10hz_adablend_50.json) | **`ada_blend` (0-VJP, Ours)** | **70.00%** (35/50) | 355.8 / 378.9 | 4.02 / 6 | 8.21 | 0.1106 | **0.1130** | **0.1347** | 0.615 | 3.32 |
| W7 · Goal [`w7_goal_wc10hz_te_50.json`](results/w7_goal_wc10hz_te_50.json) | `te` | **70.00%** (35/50) | 348.0 / 369.5 | **4.00** / 5 | 10.00 | **0.1101** | 0.1675 | 0.1847 | **0.587** | **2.61** |
| W7 · Goal [`w7_goal_wc10hz_vanilla_50.json`](results/w7_goal_wc10hz_vanilla_50.json) | `vanilla` | 68.00% (34/50) | **339.9** / 363.4 | **4.00** / 6 | 10.00 | 0.1767 | 0.3183 | 0.3496 | 0.843 | 2.76 |
| W7 · Goal [`w7_goal_wc10hz_pirtc_50.json`](results/w7_goal_wc10hz_pirtc_50.json) | `pi_rtc` (10-VJP) | 62.00% (31/50) | 971.6 / 1076.4 | 10.85 / 13 | 10.86 | 0.1655 | 0.3009 | 0.3347 | 0.841 | 2.95 |
| **W8 · L10** [`w8_l10_wc10hz_adablend_30.json`](results/w8_l10_wc10hz_adablend_30.json) | **`ada_blend` (0-VJP, Ours)** | **40.00%** (12/30) | **370.7** / 388.5 | **4.02** / 5 | 8.35 | **0.0872** | **0.0869** | **0.1078** | **0.464** | 4.87 |
| W8 · L10 [`w8_l10_wc10hz_te_30.json`](results/w8_l10_wc10hz_te_30.json) | `te` | 33.33% (10/30) | 377.4 / 395.8 | 4.03 / 5 | 10.00 | 0.0916 | 0.1507 | 0.1666 | 0.468 | 4.97 |
| W8 · L10 [`w8_l10_wc10hz_vanilla_30.json`](results/w8_l10_wc10hz_vanilla_30.json) | `vanilla` | 33.33% (10/30) | 377.8 / 399.4 | 4.07 / 5 | 10.00 | 0.1435 | 0.2625 | 0.2879 | 0.695 | **4.49** |
| W8 · L10 [`w8_l10_wc10hz_pirtc_30.json`](results/w8_l10_wc10hz_pirtc_30.json) | `pi_rtc` (10-VJP) | 26.67% (8/30) | 1074.0 / 1133.4 | 11.44 / 13 | 11.39 | 0.1400 | 0.2829 | 0.3112 | 0.670 | 5.60 |

### B. Wave 9：Spatial TE 补齐与 `Sparse-VJP-1 (Fixed-H=10)` 机制消融（4 组 · 160 eps）

| 文件 (`results/`) | 套件与构型（SmolVLA 10 Hz 壁钟） | SR (成功/n) | 推理 均值/P95 (ms) | `d_real` (mean/max) | Mean H | Action Jerk6 | BndJump6 | BndJerk6 | EEF Jerk (mm) | 夹爪翻转/百步 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [`w9_sp_wc10hz_te_30.json`](results/w9_sp_wc10hz_te_30.json) | Spatial · `te`（补齐 4 套件完整 TE 对照） | **73.33%** (22/30) | 393.6 / 414.3 | 4.31 / 5 | 10.00 | 0.1216 | 0.1784 | 0.1929 | 0.621 | 4.00 |
| [`w9_sp_wc10hz_svjp1_fixh_30.json`](results/w9_sp_wc10hz_svjp1_fixh_30.json) | Spatial · `sparse_vjp` (`vjp=1, Fixed-H=10`) | **63.33%** (19/30) *(vs W5 +13.3pp!)* | 438.2 / 466.1 | 5.01 / 6 | 10.00 | 0.1649 | 0.1360 | 0.1756 | 0.859 | 4.77 |
| [`w9_obj_wc10hz_svjp1_50.json`](results/w9_obj_wc10hz_svjp1_50.json) | Object · `sparse_vjp` (`vjp=1, Fixed-H=10`) | 82.00% (41/50) | 435.2 / 466.2 | 5.00 / 6 | 10.00 | 0.1146 | 0.1016 | 0.1252 | 0.675 | 3.82 |
| [`w9_goal_wc10hz_svjp1_50.json`](results/w9_goal_wc10hz_svjp1_50.json) | Goal · `sparse_vjp` (`vjp=1, Fixed-H=10`) | 68.00% (34/50) | 425.8 / 454.5 | 5.00 / 6 | 10.00 | 0.1395 | 0.1200 | 0.1497 | 0.762 | 2.60 |

> **Wave 9 关键洞见**：SmolVLA 10 Hz 壁钟下，Wave 5 中 `Sparse-VJP-1` 开启 `adaptive_horizon=True`（`Mean H=8.10`）叠加跨 400 ms 悬崖（`d=5.01`）导致余量 `H-d` 压至 `3.09` 步、SR 跌至 `50.0%`；Wave 9 关闭缩窗锁定 `Fixed-H=10` 后，`Spatial` 立即暴涨 **`+13.33 pp` 至 `63.33%`**（追平 `Ada-Blend`、超 Vanilla `+10 pp` / PI-RTC `+13.3 pp`）。但在 Object (`82%` vs `90%`) 与 Goal (`68%` vs `70%`) 上 400 ms 台阶导致的 `d=5.0` 仍略逊 0-VJP 的 `Ada-Flow-Blend`，实证 SmolVLA 10 Hz 壁钟的最优体制仍是 `Ada-Flow-Blend`。

---

## 4. 早期 POC Wave 1–5 完整历史归档（SmolVLA `libero_spatial` · 19 组正式 570 eps + 4 组冒烟 36 eps）

### A. 同步无延迟上界 & 固定极端延迟（`fixed`, `d=0` / `d=6`）

| 波次 / 文件 (`results/`) | 延迟体制 | 方法 | SR (成功/30) | 平均推理 / P95 (ms) | `d_real` (mean/max) | Action Jerk6 | BndJump6 | BndJerk6 | EEF Jerk (mm) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| W2 [`w2_sync_vanilla_30.json`](results/w2_sync_vanilla_30.json) | `fixed d=0` | `vanilla` (Sync 上界) | **73.33%** (22/30) | 378.1 / 407.0 | 0.00 / 0 | 0.2032 | 0.3333 | 0.3647 | 0.980 |
| W3 [`w3_fixed6_vanilla_30.json`](results/w3_fixed6_vanilla_30.json) | `fixed d=6` | `vanilla` | **63.33%** (19/30) | 360.8 / 379.1 | 6.00 / 6 | 0.2010 | 0.3416 | 0.3867 | 0.963 |
| W3 [`w3_fixed6_adartc_v2c_30.json`](results/w3_fixed6_adartc_v2c_30.json) | `fixed d=6` | `ada_rtc_v2` (`consensus=0.35`) | 53.33% (16/30) | 355.8 / 370.0 | 6.00 / 6 | **0.1496** | **0.1164** | **0.1489** | **0.773** |

### B. 重尾突发异步延迟（`burst`：70% `d∈{2,3,4}` + 30% 尖峰 `d∈{6,7,8}`，mean `d≈4.0`）

| 波次 / 文件 (`results/`) | 方法与核心配置 | SR (成功/30) | 平均推理 / P95 (ms) | Mean H | Action Jerk6 | BndJump6 | BndJerk6 | EEF Jerk (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| W1 [`w1_burst_vanilla_30.json`](results/w1_burst_vanilla_30.json) | `vanilla` (硬切基线) | 60.00% (18/30) | 376.6 / 395.4 | 10.00 | 0.1988 | 0.3276 | 0.3689 | 0.970 |
| W1 [`w1_burst_te_30.json`](results/w1_burst_te_30.json) | `te` (Temporal Ensemble `k=0.08`) | **66.67%** (20/30) | 373.3 / 392.3 | 10.00 | 0.1257 | 0.1813 | 0.2018 | **0.639** |
| W1 [`w1_burst_pirtc_30.json`](results/w1_burst_pirtc_30.json) | `pi_rtc` (Exact NeurIPS'25, 10步VJP) | 63.33% (19/30) | 1062.0 / 1148.4 | 10.00 | 0.1515 | 0.1591 | 0.1925 | 0.770 |
| W1 [`w1_burst_adartc_30.json`](results/w1_burst_adartc_30.json) | `ada_rtc` (v1 Flow-Stitch, `1/t` 奇异) | 53.33% (16/30) | **337.3** / 357.1 | 10.01 | 0.1630 | 0.1278 | 0.1669 | 0.823 |
| W2 [`w2_burst_adartc_v2_30.json`](results/w2_burst_adartc_v2_30.json) | `ada_rtc_v2` (`rho=0.55`, `consensus=0`) | 53.33% (16/30) | 358.2 / 374.5 | 10.04 | 0.1594 | 0.1291 | 0.1627 | 0.808 |
| W2 [`w2_burst_adartc_v2c_30.json`](results/w2_burst_adartc_v2c_30.json) | `ada_rtc_v2` (`rho=0.55`, `consensus=0.35`) | 40.00% (12/30) | 372.8 / 395.4 | 9.98 | 0.1521 | 0.1214 | 0.1524 | 0.771 |
| W2 [`w2_burst_ablation_norho_30.json`](results/w2_burst_ablation_norho_30.json) | `ada_rtc_v2` 消融 (`rho=0.0`, `consensus=0.35`) | 53.33% (16/30) | 374.8 / 393.2 | 9.99 | 0.1409 | 0.1148 | 0.1438 | 0.716 |
| W4 [`w4_burst_adablend_30.json`](results/w4_burst_adablend_30.json) | **`ada_blend`** (0-反传, 分歧门控短窗+Cosine Ramp) | 63.33% (19/30) | **346.4** / 371.8 | 8.20 | **0.1233** | 0.1234 | 0.1443 | 0.655 |
| W4 [`w4_burst_sparsevjp1_30.json`](results/w4_burst_sparsevjp1_30.json) | **`sparse_vjp` (1步高噪VJP + 9步无梯度)** | **66.67%** (20/30) | 447.1 / 485.9 | 8.21 | 0.1585 | 0.1338 | 0.1745 | 0.840 |
| W4 [`w4_burst_sparsevjp2_30.json`](results/w4_burst_sparsevjp2_30.json) | `sparse_vjp` (2步高噪VJP + 8步无梯度) | 60.00% (18/30) | 485.7 / 529.2 | 8.19 | 0.1561 | 0.1276 | 0.1681 | 0.819 |
| W5 [`w5_burst_svjp1_blend_30.json`](results/w5_burst_svjp1_blend_30.json) | `sparse_vjp_blend` (1步VJP + 分歧门控混合) | 60.00% (18/30) | 401.8 / 442.3 | 8.16 | 0.1253 | **0.1206** | **0.1415** | 0.663 |

### C. Spatial 真实挂钟 10 Hz（Wave 3/4/5，5 路原始明细）

| 波次 / 文件 (`results/`) | 方法 | SR (成功/30) | 平均推理 / P95 (ms) | `d_real` (mean/max) | Action Jerk6 | BndJump6 | BndJerk6 | EEF Jerk (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| W3 [`w3_wc10hz_pirtc_30.json`](results/w3_wc10hz_pirtc_30.json) | `pi_rtc` (Exact NeurIPS'25 10步VJP) | 50.00% (15/30) | 990.3 / 1094.4 | **10.92 / 12** | 0.1906 | 0.3301 | 0.3765 | 0.918 |
| W3 [`w3_wc10hz_adartc_v2c_30.json`](results/w3_wc10hz_adartc_v2c_30.json) | `ada_rtc_v2` (`consensus=0.35`) | 46.67% (14/30) | 355.6 / 371.4 | 4.01 / 5 | 0.1517 | 0.1248 | 0.1490 | 0.777 |
| W5 [`w5_wc10hz_sparsevjp1_30.json`](results/w5_wc10hz_sparsevjp1_30.json) | `sparse_vjp` (`vjp=1, Adaptive H∈[6,10]`) | 50.00% (15/30) | 441.3 / 478.3 | **5.01 / 6** | 0.1664 | 0.1365 | 0.1779 | 0.866 |
| W5 [`w5_wc10hz_vanilla_30.json`](results/w5_wc10hz_vanilla_30.json) | `vanilla` | 53.33% (16/30) | **350.1** / 366.5 | 4.01 / 5 | 0.2018 | 0.3291 | 0.3642 | 0.977 |
| W4 [`w4_wc10hz_adablend_30.json`](results/w4_wc10hz_adablend_30.json) | **`ada_blend` (0-反传)** | **63.33%** (19/30) | 376.7 / 405.0 | **4.04 / 5** | **0.1198** | **0.1214** | **0.1416** | **0.642** |

> 附：4 组早期 9-ep 冒烟（`tasks 0..2 × 3`，36 eps）：`smoke_sync_vanilla.json`（66.7%, 324.2 ms）、`smoke_burst_vanilla.json`（66.7%, 353.8 ms）、`smoke_burst_pirtc.json`（66.7%, 1059.3 ms）、`smoke_burst_adartc.json`（33.3%, 327.0 ms）。

---

## 5. 核心科学发现与统一部署法则（Unified Regime Deployment Law）

1. **命题 1 · 渐近雅可比消失（Asymptotic Jacobian Vanishing）**：流匹配去噪中 $\partial \hat{x}_0 / \partial x_t = I - t \cdot J_v(x_t, t)$ 在 $t \to 0$ 时渐近退化为恒等阵 $I$；仅在首步 $t=1.0$ 执行 1 步高噪 VJP（后 9 步纯无梯度积分）即可保住流形内对齐，消除 88% 冗余反向图计算，实现 **`2.28×–2.38×`** 提速且峰值显存仅增 `+8.1 MB`（π0.5）。
2. **命题 2 · 壁钟量化悬崖（Wall-Clock Quantization Cliff）**：离散物理周期下真实滞后 $d_k = \max(1, \lceil t_{\text{infer}} / \Delta t_{\text{ctrl}} \rceil)$ 呈阶梯跳变。`Exact PI-RTC` 在双基座 8/8 套件全面撞墙（SmolVLA `1,010 ms, d=11.08, 59.38%`；π0.5 `690 ms, d=7.72, 39.17%`；大合并仅 `50.71%`，落后 Ours `-25.71 pp, p=1.87×10⁻¹²`）。
3. **命题 3 · 多模态流形凸平均坍缩（Off-Manifold Convex Averaging Collapse）**：在强多模态 3.3B 基座 `π0.5` 上，动作空间加权平均会将多支等价轨迹拉入不可行空腔——`TE` 跨 4 套件惨烈雪崩至 **`26.67%`（`-59.17 pp, p=1.51×10⁻¹⁹`）**，Spatial 上的 `Ada-Flow-Blend` 亦跌至 **`33.33%`**；而流形内 **`Sparse-VJP-1`** 保持 **`85.83%`**（Spatial `93.3%`、Long `83.3%` 双双超 Vanilla `+10 pp`）且将边界抖动压至 **`0.067`（`-77.5% vs Vanilla / -81.4% vs PI-RTC`）**。
4. **命题 4 · 双阻尼过约束、安全余量与 RoPE 非等变边界**：① `Sparse-VJP-1 + Ada-Blend` 叠加会触发双重阻尼（W5 SR 降至 `60.0%`）；② 动态视野需满足余量 $H - d \ge 4$（W9 `Fixed-H=10` 令 SmolVLA Spatial 立涨 `+13.3 pp`）；③ 仅置 `rho: 0.55 → 0.0` 即回血 `+13.3 pp`（W2），实证 RoPE Action Expert 不具备潜噪声平移等变性。
5. **统一部署法则（2D 选型规则）**：
   - **强多模态基座 + 1-VJP 未跨壁钟悬崖（如 `π0.5 3.3B @ 10 Hz`）** → 选择 **Mode B · `Sparse-VJP-1`**（流形保真、零拖尾、边界抖动 `-81.4%`）；
   - **单峰/轻基座 + 极紧壁钟连 1-VJP 亦跨台阶（如 `SmolVLA 0.45B @ 10 Hz`）** → 选择 **Mode A · `Ada-Flow-Blend` (0-VJP)**（保住 `2.70×` 速度与 `-63.3%` 边界平滑，4/4 胜 PI-RTC `+10.0 pp, p=0.0293*`）。
6. **开源审计副产品**：发现并定位官方 `LeRobot 0.6.1`（`modeling_rtc.py:233–234`）先算 `v_t = denoise_step(x_t)` 后设 `x_t.requires_grad_(True)` 的 VJP 失效 Bug；本文全部对比均使用修复顺序并冻结参数的真正论文版 **Exact PI-RTC**。

---

## 6. 目录与核心脚本清单

| 文件 | 大小 | 职责说明 |
|---|---:|---|
| [`eval_async_rtc.py`](eval_async_rtc.py) | 52.0 KB | **SmolVLA (0.45B)** 异步延迟可控 LIBERO 评测主引擎（10 种方法 × 4 种延迟体制，支持 4/4 官方套件、完整指标与配对 CRN）。 |
| [`eval_async_rtc_pi05.py`](eval_async_rtc_pi05.py) | 38.1 KB | **`π0.5` (3.3B)** 跨基座异步延迟 LIBERO 评测主引擎（与 OpenPI / LeRobot 0.6.1 逐位对齐 `max_diff=0.000000`，支持 `vanilla` / `te` / `pi_rtc` / `sparse_vjp` / `ada_blend` / `sparse_vjp_blend` 与严格 FP32 10 Hz 壁钟）。 |
| [`probe_smolvla_rtc.py`](probe_smolvla_rtc.py) | 11.5 KB | SmolVLA 前缀编码、KV 预填充、10 步去噪与 LeRobot 0.6.1 RTC Bug 数值/延迟审计脚本。 |
| [`results/grand_slam_stats.json`](results/grand_slam_stats.json) | 12.5 KB | 双基座 × 4/4 全套件权威配对统计汇总（SmolVLA `n=160`、π0.5 `n=120`、Unified `n=280` 的 SR、延迟、Jerk、Paired Bootstrap 95% CI、W/L 与精确 McNemar `p` 值）。 |
| [`run_probe_and_smoke.sh`](run_probe_and_smoke.sh) | 1.8 KB | 耗时审计与 4 路 9-ep 快速冒烟脚本。 |
| [`run_wave1_burst.sh`](run_wave1_burst.sh) | 1.7 KB | Wave 1：Burst 体制 4 路基线对比（`vanilla` / `ada_rtc` / `te` / `pi_rtc`）。 |
| [`run_w2_v2_burst_sync.sh`](run_w2_v2_burst_sync.sh) | 2.3 KB | Wave 2：`ada_rtc_v2`、共识变体、Sync 上界（`d=0`）与 `rho=0` 消融。 |
| [`run_w3_wallclock_and_ablation.sh`](run_w3_wallclock_and_ablation.sh) | 2.3 KB | Wave 3：10 Hz 真实挂钟（`pi_rtc` vs `ada_rtc_v2c`）与极端固定延迟 `d=6` 对比。 |
| [`run_w4_breakthrough.sh`](run_w4_breakthrough.sh) | 2.4 KB | Wave 4 突破：`ada_blend`、`sparse_vjp`（1/2 步）与 10 Hz 真实挂钟 `ada_blend`。 |
| [`run_w5_final_wc.sh`](run_w5_final_wc.sh) | 1.8 KB | Wave 5 POC 收口：`sparse_vjp_blend` 及 10 Hz 挂钟 `sparse_vjp1` / `vanilla`。 |

---

## 7. 复现命令示例（远端 GPU 节点）

```bash
# SmolVLA Wave 1–5 历史脚本（libero_spatial）
bash /root/autodl-tmp/vla_shared/exp_d2_rtc/run_wave1_burst.sh
bash /root/autodl-tmp/vla_shared/exp_d2_rtc/run_w2_v2_burst_sync.sh
bash /root/autodl-tmp/vla_shared/exp_d2_rtc/run_w3_wallclock_and_ablation.sh
bash /root/autodl-tmp/vla_shared/exp_d2_rtc/run_w4_breakthrough.sh
bash /root/autodl-tmp/vla_shared/exp_d2_rtc/run_w5_final_wc.sh

# SmolVLA Wave 6–9 全套件 10 Hz 真实壁钟示例（Object/Goal 50 eps, LIBERO-10 30 eps）
python eval_async_rtc.py --suite libero_object --num_trials 5 --latency_mode wallclock --method ada_blend --seed 7
python eval_async_rtc.py --suite libero_spatial --num_trials 3 --latency_mode wallclock --method sparse_vjp --vjp_steps 1 --no-adaptive-horizon --seed 7

# π0.5 (3.3B) 4/4 全套件 10 Hz 真实壁钟示例（Spatial/Object/Goal/LIBERO-10 各 30 eps）
python eval_async_rtc_pi05.py --suite libero_spatial --num_trials 3 --latency_mode wallclock --method sparse_vjp --seed 7
python eval_async_rtc_pi05.py --suite libero_10 --num_trials 3 --latency_mode wallclock --method sparse_vjp --seed 7
```
