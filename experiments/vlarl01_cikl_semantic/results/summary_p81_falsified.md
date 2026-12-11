# FRONTIER-03 (`VLARL-01 / CI-KL`) — `P81` 预注册排雷实证止损结题报告

- **任务 ID**：`p81_frontier03_vlarl_cf`（`l40s-1` `/workspace/auto_queue`，总耗时 `2651.0 s`，全量段 `2308.4 s`）
- **配对官方开源模型**：
  - `SFT`：`RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT`
  - `PPO (RL)`：`RLinf/RLinf-Pi05-PPO-LIBERO-130`
- **法医级对齐与审计确认**：
  - 官方 `openpi` `pi05_libero` 配方校准验证（`p81_cal_align`：`C1_h10_nodisc_quant_ecam` 取得标准 `libero_object` `3/3 = 100%`）；
  - 严格 FP32 权重与推理，Actor 键名零缺漏（剔除 PPO 8 个 `value_head.*` critic 键、还原 SFT tied embedding 后 `missing_keys=[]`、`unexpected_keys=[]`）；
  - 两模型 `norm_stats.json` SHA-256 逐位一致（`dae37d79a22108af83df9189c6710a3ec8e077d65b28e34bdf1da724e5ae30f1`），参数指纹 L2 差值 `0.079476`（实证确认同源 PPO 权重更新）；
  - Bit-Exact 配对 CRN（同 `env.seed(7)`、同 `initial_states`、同每步重规划流噪声种子），标准无 BOM UTF-8 JSON 落盘：`results/p81_frontier03_vlarl_cf.json`（`201,136` 字节）。

---

## 1. 核心闭环实测数据（配对 CRN + 双侧 Exact McNemar 检验）

### A. 标准 LIBERO 锚定（`n = 20` 对）

| 套件 | 样本量 `n` | `SFT` 成功率 | `PPO` 成功率 | `Δ (PPO − SFT)` | `n10 / n01` | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 7 | 85.7% (6/7) | 85.7% (6/7) | 0.0 pp | 0 / 0 | 1.000 |
| `libero_object` | 7 | 100.0% (7/7) | 100.0% (7/7) | 0.0 pp | 0 / 0 | 1.000 |
| `libero_10` | 6 | 83.3% (5/6) | 100.0% (6/6) | +16.7 pp | 0 / 1 | 1.000 |
| **标准合计** | **20** | **90.0% (18/20)** | **95.0% (19/20)** | **+5.0 pp** | **0 / 1** | **1.000** |

> 锚定门禁完全通过：`SFT >= 65%` 且 `PPO > SFT`。

### B. 官方 `LIBERO-CF` 闭环反事实（全 35 任务覆盖，`n = 60` 对）

| 套件 | `n` | 指标 | `SFT` | `PPO` | `Δ (PPO − SFT)` | `n10 / n01` | Exact McNemar `p` |
|---|---:|---|---:|---:|---:|---:|---:|
| `libero_cf_object` | 20 | `F.Succ` | 55.0% (11/20) | 55.0% (11/20) | 0.0 pp | 1 / 1 | 1.000 |
| `libero_cf_object` | 20 | `B.Succ` | 35.0% (7/20) | 30.0% (6/20) | −5.0 pp | 2 / 1 | 1.000 |
| `libero_cf_spatial` | 30 | `F.Succ` | 30.0% (9/30) | 36.7% (11/30) | +6.7 pp | 1 / 3 | 0.625 |
| `libero_cf_spatial` | 30 | `B.Succ` | 33.3% (10/30) | 40.0% (12/30) | +6.7 pp | 0 / 2 | 0.500 |
| `libero_cf_long` | 10 | `F.Succ` | 60.0% (6/10) | 80.0% (8/10) | +20.0 pp | 0 / 2 | 0.500 |
| `libero_cf_long` | 10 | `B.Succ` | 10.0% (1/10) | 10.0% (1/10) | 0.0 pp | 0 / 0 | 1.000 |
| **CF 合计 (`F.Touch`)** | **60** | `F.Touch` | **63.3% (38/60)** | **61.7% (37/60)** | **−1.7 pp** | **1 / 0** | **1.000** |
| **CF 合计 (`F.Succ`)** | **60** | `F.Succ` | **43.3% (26/60)** | **50.0% (30/60)** | **+6.7 pp** | **2 / 6** | **0.289** |
| **CF 合计 (`B.Touch`)** | **60** | `B.Touch` | **43.3% (26/60)** | **40.0% (24/60)** | **−3.3 pp** | **3 / 1** | **0.625** |
| **CF 合计 (`B.Succ`)** | **60** | `B.Succ` | **30.0% (18/60)** | **31.7% (19/60)** | **+1.7 pp** | **2 / 3** | **1.000** |

### C. 辅助诊断：跨反事实/偏置指令初始动作灵敏度（`cf_lang_sens_l2_t0`）

- `libero_cf_object`：`SFT 0.3947` → `PPO 0.4593`
- `libero_cf_spatial`：`SFT 0.3474` → `PPO 0.3928`
- `libero_cf_long`：`SFT 0.4026` → `PPO 0.5160`
- **全量均值**：`SFT 0.3723` → `PPO 0.4355`（**`+16.96%`**，不降反升）

---

## 2. 预注册门禁核对与证伪归因

- `anchor_sft_ge_65pct_and_ppo_ge_sft`：`True`（`90.0% → 95.0%`）
- `anchor_strict_ppo_gt_sft`：`True`（`+5.0 pp`）
- `sft_cf_support_ge_15pct`：`True`（`F.Succ(SFT) = 43.3%`，无地板/天花板效应）
- `f_succ_drop_ge_10pp_p_lt_005`：**`False`**（方向相反：`+6.67 pp`，`p = 0.289`）
- `b_succ_rise_ge_10pp_p_lt_005`：**`False`**（仅 `+1.67 pp`，`p = 1.000`）
- **最终裁决**：**`STOP_FALSIFIED`（严格证伪止损结题）**

### 物理与机制归因
1. **意图路由未发生语义剥离**：`F.Touch` 在 SFT 与 PPO 间几乎逐局一致（`63.3% vs 61.7%`，仅 1/60 差异局），`B.Touch` 反而略降（`43.3% → 40.0%`）；说明在主流多任务 RLinf PPO（主要微调 300M 动作专家）下，PaliGemma-2B 视觉-语言条件路由并未被稀疏奖励剥离。
2. **PPO 提升了触碰后的闭环操控转化率**：`F.Succ / F.Touch` 条件转化率由 SFT 的 `26/38 (68.4%)` 升至 PPO 的 `30/37 (81.1%)`，因此在 3 个官方 `LIBERO-CF` 套件上反事实跟随成功率反而整体上升 `+6.7 pp`（`43.3% → 50.0%`）。
3. **结论**：原假说“稀疏奖励在线 RL 会系统性诱发 VLA 语义剥离导致反事实指令成功率比 SFT 显著崩塌”在真实主流开源 `Pi0.5` SFT vs PPO 权重与官方 `LIBERO-CF` 上被直接证伪，不再投入任何 CI-KL 训练算力。
