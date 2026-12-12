# 2026 Q3–Q4 Robot-Use Agents (RUA) 研究规划与 Stage 1–3 诚实复盘终局台账

> ⚠️ **[SAC 法医审计状态声明]** 本页已按 2026-12-12 全仓终局清盘口径与 [`docs/MASTER_IDEA_LEDGER.md`](MASTER_IDEA_LEDGER.md) 100% 同步。早期 `RUA-02` 的 `P56 (96.67%)` 与 `P72 (95.37%)` 因含公式喂招/特权/不公平缩方差已作废，一切结论以零特权真 RGB-D `P78/P79` 与 `P57/P58` 实测为准。  
> **最后更新**：2026-12-12 13:00 CST  
> **硬件与数值铁律**：全程仅使用 `l40s-1`（NVIDIA L40S 48GB，统一经 `/workspace/auto_queue` 独占运行，0 占 4090/5090），严格 **FP32**、配对 CRN、零特权观测，严守 Veto 1–6 准入门禁。

---

## 一、Wave 1 三条 RUA 候选线终局实测总表（真实无夸大口径）

| 编号 | 队列位 | 研究链条 | 真实核实核心数据（Strict FP32, Paired CRN） | 最终 SAC 定级 |
|---|---|---|---|---|
| **`RUA-01`** | `P58` | **PhaseBudget-RUA**<br>接触相变思考预算对偶调节 | • `12mm/7mm` 24 对 CRN：`phase_dual_ours 50.0% (75%/25%)` 反输非思考高频迭代 `fastrua_uniform_short 79.2% (91.7%/66.7%, -29.2 pp)`，且去思考消融 `phase_h_only 58.3%` 亦胜 `phase_dual_ours 50.0%`。<br>• 根因：4B 模型接触区开 `<think>` 消耗预算挤占有效物理试探轮数；且属自建无重力方孔玩具。 | **⛔ L0 已证伪止损 (`FALS-11`)** |
| **`RUA-02`** | `P78` (4B)<br>`P79` (8B)<br>*(早期 `P56/P72` 已作废)* | **PhyType-RUA**<br>物理精度类型系统 `UncertainArray` + `PrecisionTypeError` | • **⚠️ 早期 `P56 (96.67%)` 与 `P72 (95.37%)` 已作废**（含 Prompt 公式喂招、特权 `occluder_xy`/解析协方差注入、`no_prop` 人为 `/4.5` 缩方差与 `gravity=0`）。<br>• **零特权终检 `P78/P79`（108 组真 RGB-D + 真重力 `-9.81`，无公式 Prompt）**：`Qwen3-4B ours 40.74%`、`Qwen3-8B ours 63.89%`，均显著落后于 0-LLM 3 行解析正交上界 `analytic_orth_oracle 89.81% (-49.07 / -25.92 pp, p=1e-6)` 与公平 `+90°` 双视角 `fixed_orth_2_view 83.33% (-42.59 / -19.44 pp)`，且 `8B vs no_prop (+1.85 pp, p=0.50)` / `vs msg_only (+2.78 pp, p=0.68)` 均不显著。 | **⛔ L0 已证伪止损 (`FALS-17`, `VETO1_TRIVIAL_BEATEN`)** |
| **`RUA-03`** | `P57` (`908.7s`) | **ContractRUA**<br>AST 切片 `@requires` 物理契约 + 微创修补 | • `P57` 96 对 CRN：`ID 100.0% (0 tok)`；Shift 72 对 `ours 68.06%`（朝向/尺度双 `100%`，AST 零动作拦截 `100%`）。<br>• **⚠️ 审计缺陷（严禁宣称 `+68 pp`）**：`zero_memory_scratch` 基线因字典键名不一致报错全 `0%` 不可比，且 `shift_clearance` 仅 `4.2%` (`verdict=REVIEW_OR_STOP`)，同时场景属自建搁板玩具。 | **🟡 L2 冻结待修（非公开 3D 基准，基线待修清）** |

---

## 二、`RUA-02 PhyType-RUA` Stage 3 Clean 双基座终极法医实测明细（`P78` & `P79`）

- **实验脚本**：[`experiments/rua02_phytype_runtime/run_stage3_clean.py`](../experiments/rua02_phytype_runtime/run_stage3_clean.py)（SAC 绿灯零特权版，真 `mujoco.Renderer` RGB-D + 局部平面去趋势残差 MAD 经验方差 + 真重力 `-9.81` + 固定原点首帧相机 + 均匀随机 2-杂物 + 诚实 `no_prop` + 公平 `+90°` `fixed_orth_2_view` + 预算对等 0-LLM `analytic_orth_oracle` + 无公式无喂招 Prompt）。
- **落盘结果**：
  - `P78` (`Qwen3-4B` FP32, `4m 12s`, 108 组 CRN × 7 方法 = 756 回合)：[`results/rua02_stage3_clean_4b_fp32.json`](../experiments/rua02_phytype_runtime/results/rua02_stage3_clean_4b_fp32.json)
  - `P79` (`Qwen3-8B` FP32, `~12m`, 108 组 CRN × 7 方法 = 756 回合)：[`results/rua02_stage3_clean_8b_fp32.json`](../experiments/rua02_phytype_runtime/results/rua02_stage3_clean_8b_fp32.json)

| 方法（108 组严格 CRN，真 RGB-D + 真重力 -9.81） | `cluttered_grasp` | `lever_frame_place` | `systematic_depth_bias` | **综合 SR** | 平均视角 |
|---|---:|---:|---:|---:|---:|
| `point_float_vanilla` | 52.8% | 36.1% | 13.9% | **34.3%** | 1.33 |
| `blind_retry` | 52.8% | 47.2% | 16.7% | **38.9%** | 2.10 |
| `fixed_orth_2_view` *(+90°公平正交)* | 91.7% | 75.0% | 83.3% | **83.3%** | 2.65 |
| **`analytic_orth_oracle`** *(PhyType 引擎 + 0-LLM 2-try 解析上界)* | 88.9% | **86.1%** | **94.4%** | **89.8%** | 2.63 |
| `Qwen3-4B`: `phytype_no_prop` *(无公式直出小数)* | 61.1% | 47.2% | 13.9% | 40.7% | 2.50 |
| `Qwen3-4B`: `phytype_msg_only` *(无公式直出小数)* | 69.4% | 66.7% | 50.0% | 62.0% | 2.57 |
| **`Qwen3-4B`: `phytype_ours`** *(无公式直出小数)* | **61.1%** | **47.2%** | **13.9%** | **40.7%** | 2.57 |
| `Qwen3-8B`: `phytype_no_prop` *(无公式直出小数)* | 77.8% | 52.8% | 55.6% | 62.0% | 2.48 |
| `Qwen3-8B`: `phytype_msg_only` *(无公式直出小数)* | 72.2% | 55.6% | 55.6% | 61.1% | 2.63 |
| **`Qwen3-8B`: `phytype_ours`** *(无公式直出小数)* | **77.8%** | **58.3%** | **55.6%** | **63.9%** | 2.56 |

- **终局教训沉淀**：
  1. `UncertainArray` 协方差传播 + 0-LLM 2-try 解析几何上界确实达到 `89.81%`（高于 `vanilla 34.3%` 与 `fixed_orth_2_view 83.3%`），但该增益来自 3 行确定性解析几何，而非 LLM；
  2. 剥离公式喂招与特权后，开源 `Qwen3-4B (40.74%)` 与 `Qwen3-8B (63.89%)` 均无法靠直接口算连续 3D 正交浮点坐标逼近 0-LLM 解析上界，触发 **Veto 1 (`VETO1_TRIVIAL_BEATEN`)**，已正式止损结题并交还 `l40s-1` 算力，严禁重启耗卡。
