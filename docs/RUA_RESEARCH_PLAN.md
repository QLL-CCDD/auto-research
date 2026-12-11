# 2026 Q3–Q4 Robot-Use Agents (RUA) 三线整篇论文研究规划与 Stage 1 Pilot 实证总决断

> **最后更新**：2026-12-12 03:26 CST  
> **硬件与数值铁律**：全程仅使用 `l40s-1`（NVIDIA L40S 48GB，统一经 `/workspace/auto_queue` 独占运行，0 占 4090/5090），严格 **FP32**、配对 CRN、零特权观测、3 档连续难度防单点悬崖审计。

---

## 一、Stage 1 三线真实 `Qwen3-4B` FP32 + 真 3D MuJoCo Pilot 总决断

| 排位 | 队列位 & 耗时 | 研究链条 | 真实硬实证核心数据（Strict FP32, Paired CRN） | 最终定级 |
|---|---|---|---|---|
| **🏆 #1 头号主攻** | `P56` (`179.1s`) | **RUA-02 `PhyType-RUA`**<br>物理精度类型系统 `UncertainArray` + `PrecisionTypeError` | • 90 对 CRN（3 档深度噪声 `0.25/0.8/1.6x`）：**`Ours 96.67%`** 暴赢 `Vanilla 34.44% (+62.23 pp)`、`BlindRetry 43.33% (+53.34 pp)`、`NoProp消融 84.44% (+12.23 pp)`。<br>• 空抓 `59→3 (-94.92%)`、碰倒 `8.89%→1.11%`、视角 `1.88 < Always-2-View 2.00`。<br>• 原生 $\rho_P$ 精度悬崖实锤：`rho<0.8 72.7% → 0.8~1.5 52.6% → rho≥1.5 21.7% (-51.1 pp)`；4B 模型 `100%` 自主写出主动观测代码（`0.74–0.80s`）。 | **🔥 STRONG GO（晋级 Stage 2 头号冲顶线）** |
| **🥈 #2 强力副线** | `P57` (`908.7s`) | **RUA-03 `ContractRUA`**<br>AST 切片 `@requires` 物理契约 + 微创修补 | • 96 对 CRN（ID + 3 类 Shift）：`ID 100.0% (0 tok)` 保速；72 对 Shift 合并 **`68.06% vs Semantic 0.0% (+68.06 pp)`**，其中 `shift_orientation 100% (13 tok)`、`shift_scale 100% (36 tok)`、AST 零动作前置拦截率 **`100%`**，平均仅 `20 tok` 微创修补。<br>• *审计备忘*：`shift_clearance` 架下净空过紧（`4.2%`）且 `zero_memory_scratch` 字典键名不一致，Stage 2 须先修正公平基线与净空余量。 | **🟡 Conditional GO（二号储备线）** |
| **⛔ 已证伪止损** | `P58` (`12mm/7mm` 提前止损) | **RUA-01 `PhaseBudget-RUA`**<br>接触相变对偶步长与思维预算 | • 24 对 CRN（`12mm/7mm`）：`phase_dual_ours 50.0% (75%/25%)` 反输非思考高频迭代 `fastrua_uniform_short 79.2% (91.7%/66.7%, -29.2 pp)`，且去思考消融 `phase_h_only 58.3%` 亦胜 `phase_dual_ours 50.0%`。<br>• **核心误判沉淀**：在 4B 小体量开源 RUA 上，接触区解锁 `<think>` 会将有限预算耗于冗长无物理增益思考链，反而挤压有效物理试探轮数；自由空间大步长（省 67–91% Token）成立，但接触区应转向“高频物理回执/精度异常驱动”而非拉长文本思考。 | **⛔ 科学止损结题（已归档证伪 JSON）** |

---

## 二、`RUA-02 PhyType-RUA` Stage 2 审计作废与 Stage 3 Clean 双基座终极法医实测（⛔ 诚实科学止损结题）

- **Stage 2 (`P72`) 作废记录**：初版 `run_stage2_full.py` (`P72`, 95.37%) 经 SAC 独立盲审官 (`97fcb750`) 逐行审计查出 4 处特权与物理失真（报错喂 `suggested_cam`、读私有 `occluder_xy`、解析协方差注入、`gravity=0`），已作废并取消旧 `P73`。
- **Stage 3 Clean (`run_stage3_clean.py` v2, SAC 绿灯零特权版，真 `mujoco.Renderer` RGB-D + 平面去趋势残差 MAD 经验方差 + 真重力 `-9.81` + 固定原点首帧相机 + 均匀随机 2-杂物 + 诚实 `no_prop` + 公平 `+90°` `fixed_orth_2_view` + 预算对等 0-LLM `analytic_orth_oracle` + 无公式无喂招 Prompt)**：
  - **`P78` (`Qwen3-4B` FP32, `4m 12s`, 108 组 CRN × 7 方法 = 756 回合)**：[`results/rua02_stage3_clean_4b_fp32.json`](../experiments/rua02_phytype_runtime/results/rua02_stage3_clean_4b_fp32.json)
  - **`P79` (`Qwen3-8B` FP32, `~12m`, 108 组 CRN × 7 方法 = 756 回合)**：[`results/rua02_stage3_clean_8b_fp32.json`](../experiments/rua02_phytype_runtime/results/rua02_stage3_clean_8b_fp32.json)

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

- **最终科学裁决（⛔ 诚实止损结题，不再追加耗卡）**：
  1. **正发现**：`PhyType` 协方差传播引擎本身物理有效——0-LLM `analytic_orth_oracle` 拿下 **`89.8%`**（`+55.5 pp` vs `vanilla`、`+6.5 pp` vs 公平 `+90°` `fixed_orth_2_view`，其中非零旋转杠杆 `86.1% vs 75.0%`、未建模深度尺偏 `94.4% vs 83.3%`）。
  2. **核心负发现（止损依据）**：彻底剥离公式喂招与特权后，开源 `Qwen3-4B` (`40.7%`, `-49.1 pp vs oracle`, `p=0.0`) 与 `Qwen3-8B` (`63.9%`, `-25.9 pp vs oracle`, `p=1e-6`；`-19.4 pp vs fixed_orth_2_view`, `p=0.00075`；`vs no_prop +1.85 pp, p=0.50` / `vs msg_only +2.78 pp, p=0.68` 均不显著) **均无法靠直接口算连续 3D 正交浮点坐标逼近 3 行确定性解析几何**。实证沉淀为**“LLM 不应直接口算连续 3D 正交浮点相机坐标”**的宝贵负结果洞见，果断诚实止损结题，将全部 `l40s-1` 空卡集中供血给主攻线 **`GEO-01`**。
