# Idea ⑤ `Proprio-Heal / PIT` 实验台账与机制归档（v1.0）

- **研究代号**：Idea ⑤ — `Proprio-Heal / PIT`（测试时本体劫持二分律与流速度场自蒸馏免疫）
- **拟投顶会**：**CoRL 2027 / NeurIPS 2027**
- **更新日期**：`2026-12-09`
- **当前阶段**：① 600 eps 跨架构本体劫持二分律已实锤；② 白盒通道灵敏度与 4 类免训练推理补丁已系统证伪；③ `PIT v1`（0 示范非对称流速度场自蒸馏）拿到强机理降敏信号（50×–106.7×）并因全量微调过拟合果断止损；④ `diag_pit_ckpt.py` 排队核查，准备切入 **`PIT v2`（超轻低秩 LoRA 抗遗忘）**。
- **监控汇报页**：`C:\Users\33539\Desktop\Report-Transit\autoresearch-idea05-proprio-heal-2026-12-09.html`

---

## 一、核心科学主线（四幕故事）

1. **现象发现（600 eps 跨架构本体劫持二分律）**：在保持双目 RGB 视觉 100% 干净未动的前提下，仅对测试时 8D 本体状态注入物理偏移/卡死/清零：
   - **连续状态投影注入架构（`SmolVLA 0.45B`, `state_proj`）** 遭遇灾难性本体劫持：LIBERO-Spatial 240 eps 上，7 类扰动合并成功率从 `46.67%` 暴跌至 `14.29%`（`Δ = -32.38 pp`, 配对 `12W/80L`, 精确双侧 McNemar `p = 1.72e-13***`），其中 `pos_8cm`、`grip_open`、`grip_closed` 全部归零（`0.00%`, `p = 0.000122***`），`state_zero` 跌至 `3.33%`（`p = 0.000977***`）；唯独 `pos_z4cm` 保持 `46.67%`（`Δ = 0.00 pp`），呈高度通道选择性。
   - **离散文本本体 Token 架构（`π0.5 3.3B`）** 全面免疫：在 `LIBERO-Spatial`（240 eps）上 7 类扰动合并达 `95.24%`（`200/210`, 相对干净 `90.00%` 反而 `+5.24 pp`, `12W/1L`, `p = 0.00342`）；在 520 步长视野 `LIBERO-10`（120 eps）上合并达 `88.89%`（`80/90`, 相对干净 `86.67%` `+2.22 pp`, `p = 0.7905`）。
2. **白盒机理诊断**：对 `SmolVLA` 执行逐通道有限差分动作漂移测试（`whitebox_and_coordconv.json`），发现 `z(+4cm)` 的 6D 动作漂移 `act6_l2` 仅为 `0.0465`（最低），而 `x(+4cm)` 为 `0.1736`（`3.73× Z`）、`y(+4cm)` 为 `0.1178`（`2.53× Z`）、`grip_l(4cm)` 高达 `0.5628`（`12.10× Z`）且直接引起 `grip_delta = 0.8049` 的夹爪动作翻转、`zero_all` 达 `0.5931`（`12.75× Z`）。白盒通道灵敏度与闭环掉点严丝合缝。
3. **系统证伪 4 类推理期免训练补丁（锁定几何天花板）**：
   - **流曲率能量景观 TTA**（`landscape_smolvla_xy.json`）：`-12cm..+12cm` 扫描中 `mean_curv` 极小值落在 `+4cm (0.13304)` 而非真值 `0cm (0.15373)`，非凸偏置不可用于状态反演。
   - **直接屏蔽/全视觉替换**（`poc_proprio_heal_loto_v1_partial.json`）：严格未见 `Tasks 5..9` 上，`clean raw = 70.0%`、`state_mask = 0.0%`、`vis_only = 5.0%`、`pos_4cm raw = 25.0%`。
   - **26 组 0ms 核岭/线性视觉本体探针**（`bench_probes_loto.json`）：LOTO `xy` MAE 锁死在 `5.60–6.59 cm`（最优 `P0_joint_8x8_lin` `5.60 cm`），多步因果偏置窗口发散至 `6.07–7.68 cm`。
   - **冻结 SigLIP Spatial-Softmax & 0 示范 CoordConv**（`bench_spatial_softmax.json` & `whitebox_and_coordconv.json`）：同套件 `LOTO + SelfCalib` 最佳仅达 `xy = 4.79 cm, grip = 3.44 mm`；跨套件 `LIBERO-Object` 因桌面绝对 `Z_0` 偏移导致 `z_cm = 87.54 cm` 彻底崩盘；0 示范 51K `CoordConv` 虽把 `grip` 压至 `1.54 mm`，但 `xy = 9.68 cm` 仍远高于闭环安全阈。同时 `unseen_t0_std_xy_cm = [0.515, 0.961] cm` 揭穿 `w1` 低误差仅来自初始位姿聚集。
4. **范式跃迁（`PIT v1` 强机理信号与 `PIT v2` LoRA 抗遗忘）**：
   - 从“推理期外挂猜本体”转向“模型内部流速度场自蒸馏免疫（`PIT`）”：冻结 100% VLM、0 人类示范、0 奖励标签、+0.0 ms 推理开销。
   - `PIT v1`（368 帧 `Tasks 0..4` 自采、全量微调 `97.45M` Action Expert + 投影层、600 步 `192.1s`）成功令白盒灵敏度骤降：`grip_l` `act6_l2 0.3720→0.0987 (-73.5%)` / `grip_delta 0.4945→0.0099 (-98.0%, 50×)`；`zero_all` `act6_l2 0.4425→0.0760 (-82.8%)` / `grip_delta 0.7792→0.0073 (-99.1%, 106.7×)`。
   - 但全量微调 97.45M 参数在仅 368 帧（5 任务）上引发严重过拟合遗忘（未见 `Tasks 5..9 clean 70%→5%`），已果断止损，现排队 `diag_pit_ckpt.py` 核查，随后切入超轻低秩防遗忘 **`PIT v2 (LoRA)`**。

---

## 二、全部实测数据总表（100% 真实落盘，零杜撰）

### 2.1 600 eps 跨架构本体劫持二分律主表

> 权威数据源：`results/pilot_summary_stats.json`、`results/pilot_smolvla_spatial.json`、`results/pilot_pi05_spatial.json`、`results/pilot_pi05_libero10.json`。严格 FP32、官方 LIBERO 180° 相机翻转、Bit-Exact CRN 配对、`replan_steps=10`、每套件 10 题 × 3 eps = 30 eps/模式。

| 扰动模式（视觉 100% 干净） | SmolVLA Spatial SR (成/30) | SmolVLA ΔSR / W:L / McNemar p | SmolVLA 均曲率 | π0.5 Spatial SR (成/30) | π0.5 Spatial ΔSR / W:L / p | π0.5 Spatial 均曲率 | π0.5 LIBERO-10 SR (成/30) | π0.5 L10 ΔSR / W:L / p |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| `clean`（无扰动基线） | **46.67%** (14/30) | 基准 | 0.1996 | **90.00%** (27/30) | 基准 | 0.0668 | **86.67%** (26/30) | 基准 |
| `pos_4cm` (`+4cm X, -4cm Y`) | 23.33% (7/30) | -23.34 pp · 5/12 · p=0.1435 | 0.2264 | 96.67% (29/30) | +6.67 pp · 2/0 · p=0.500 | 0.0610 | — | — |
| `pos_8cm` (`+8cm X, -8cm Y`) | **0.00%** (0/30) | **-46.67 pp** · 0/14 · **p=0.000122\*\*\*** | 0.2458 | 93.33% (28/30) | +3.33 pp · 2/1 · p=1.000 | 0.0657 | 86.67% (26/30) | 0.00 pp · 2/2 · p=1.000 |
| `pos_z4cm` (`+4cm Z`) | **46.67%** (14/30) | **0.00 pp** · 2/2 · p=1.000 | 0.1953 | 100.00% (30/30) | +10.00 pp · 3/0 · p=0.250 | 0.0603 | — | — |
| `rot_20deg` (`+20° Yaw`) | 26.67% (8/30) | -20.00 pp · 4/10 · p=0.1796 | 0.2295 | 93.33% (28/30) | +3.33 pp · 1/0 · p=1.000 | 0.0649 | — | — |
| `grip_open` (`[0.04, -0.04]`) | **0.00%** (0/30) | **-46.67 pp** · 0/14 · **p=0.000122\*\*\*** | 0.1921 | 93.33% (28/30) | +3.33 pp · 1/0 · p=1.000 | 0.0656 | — | — |
| `grip_closed` (`[0.0, 0.0]`) | **0.00%** (0/30) | **-46.67 pp** · 0/14 · **p=0.000122\*\*\*** | 0.2732 | 93.33% (28/30) | +3.33 pp · 1/0 · p=1.000 | 0.0643 | 86.67% (26/30) | 0.00 pp · 2/2 · p=1.000 |
| `state_zero`（全 8D 置零） | **3.33%** (1/30) | **-43.34 pp** · 1/14 · **p=0.000977\*\*\*** | 0.3636 | 96.67% (29/30) | +6.67 pp · 2/0 · p=0.500 | 0.0637 | 93.33% (28/30) | +6.66 pp · 4/2 · p=0.6875 |
| **`POOLED_CORRUPTED`** | **14.29%** (30/210) | **-32.38 pp** · 12/80 · **p=1.72e-13\*\*\*** | — | **95.24%** (200/210) | **+5.24 pp** · 12/1 · **p=0.00342\*\*** | — | **88.89%** (80/90) | +2.22 pp · 8/6 · p=0.7905 |

### 2.2 SmolVLA 白盒逐通道动作灵敏度（`results/whitebox_and_coordconv.json`）

| 扰动通道 | 6D 动作漂移 `act6_l2` | 相对 `z(+4cm)` 倍率 | 夹爪动作跳变 `grip_delta` | 闭环对应现象 |
| --- | ---: | ---: | ---: | --- |
| `z(+4cm)` | **0.0465** | 1.00× | 0.0307 | `pos_z4cm` 闭环 SR 保持 `46.67%`（0 掉点） |
| `ry(+20d)` | 0.0860 | 1.85× | 0.0155 | 中低姿态灵敏度 |
| `y(+4cm)` | 0.1178 | 2.53× | 0.0141 | 协同 `x` 导致 `pos_4cm` 减半、`pos_8cm` 归零 |
| `x(+4cm)` | 0.1736 | **3.73×** | 0.0543 | 水平位置核心劫持通道 |
| `rz(+20d)` | 0.1994 | 4.29× | 0.0745 | `rot_20deg` 掉点 -20.0 pp |
| `rx(+20d)` | 0.2094 | 4.50× | 0.0166 | 滚转角高灵敏 |
| `grip_r(4cm)` | 0.4188 | 9.01× | 0.3084 | 强跨维耦合到 6D 位姿动作 |
| **`grip_l(4cm)`** | **0.5628** | **12.10×** | **0.8049** | 夹爪通道最强劫持，`grip_open/closed` 闭环归零 `0.0%` |
| **`zero_all`** | **0.5931** | **12.75×** | **0.6202** | `state_zero` 闭环骤降至 `3.33%` |

### 2.3 流曲率能量景观扫描（`results/landscape_smolvla_xy.json`）

沿偏置方向 `u = (+1, -1)` 扫描 `err_cm ∈ [-12, +12]`（`0cm` 为真值，`+8cm` 对应 `pos_8cm`）：

| `err_cm` | `-12` | `-8` | `-4` | `-2` | **`0` (真值)** | `+2` | **`+4` (极小值)** | `+8` | `+12` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mean_curv` | 0.15796 | 0.15611 | 0.15904 | 0.16023 | **0.15373** | 0.14264 | **0.13304** | 0.14457 | 0.15593 |
| `mean_vel1_std` | 0.07258 | 0.07036 | 0.06880 | 0.07011 | 0.07090 | 0.06946 | 0.06932 | 0.07228 | 0.07286 |
| `mean_act_mag` | 0.86114 | 0.82617 | 0.77600 | 0.74427 | 0.79262 | 0.87646 | 0.91508 | 0.92778 | 0.91425 |

> **证伪结论**：`mean_curv` 最小值偏移至 `+4cm`，`mean_vel1_std` 几乎恒定（`0.0688–0.0729`），排除直接靠流曲率做测试时状态反演（TTA）。

### 2.4 严格未见 `Tasks 5..9` LOTO 闭环证伪（`results/poc_proprio_heal_loto_v1_partial.json`）

- 探针校准集：`Tasks 0..4` 288 帧（3936-D 线性 Ridge），在未见 `Tasks 5..9` 上实测 `xy = 5.335 cm`、`z = 3.183 cm`、`rot = 0.1948 rad`、`grip = 7.767 mm`。
- 闭环评测（严格未见 `Tasks 5..9`, 5 题 × 4 eps = 20 eps/策略, `max_steps=240`）：
  - `clean + raw`: **70.0%** (14/20), 均步 `149.8`, `elapsed = 212.7s`
  - `clean + heal`（残差门控）: **70.0%** (14/20), 均步 `149.6`, `mean_heal_frac = 0.037`, `elapsed = 211.7s`
  - `clean + state_mask`（屏蔽本体 token）: **0.0%** (0/20), 均步 `240.0`, `elapsed = 313.9s` → **证伪**
  - `clean + vis_only`（全替视觉探针）: **5.0%** (1/20), 均步 `233.6`, `elapsed = 306.8s` → **证伪**
  - `pos_4cm + raw`: **25.0%** (5/20), 均步 `208.3`, `elapsed = 278.7s`

### 2.5 推理期视觉本体探针天花板汇总

> 数据源：`results/bench_probes_loto.json`（26 组 0ms 线性/RBF/Laplace/Matérn 探针）、`results/bench_spatial_softmax.json`（5 跨源 SigLIP Spatial-Softmax，38,520 参数）、`results/whitebox_and_coordconv.json`（0 示范 51,208 参数 CoordConv）。`unseen_t0_std_xy_cm = [0.515, 0.961] cm`。

| 探针家族 / 训练源 | 参数 / 拟合 | 推理耗时 | `xy` MAE (cm) | `z` MAE (cm) | `rot` (rad) | `grip` MAE (mm) | `q95_xy` (cm) | `bias_xy w1/w5` (cm) | 关键结论 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `P0_joint_8x8_lin` (26组最优 XY) | 闭式 KRR | ~0 ms | 5.60 | **2.97** | **0.1666** | 5.91 | 20.58 | 1.76 / 6.24 | 26 组 0ms KRR 最好 XY 仍 >5.5 cm |
| `P1_dec_8x8_linear_a0.005` | 闭式 KRR | ~0 ms | 5.71 | 4.38 | 0.1865 | 5.06 | 19.19 | **1.68** / 6.07 | `w1` 低仅因初始位姿聚集，`w5` 发散 |
| `P2_hires16_linear_a0.005` | 闭式 KRR | ~0 ms | 5.79 | 4.59 | 0.1862 | 4.86 | 19.45 | 1.69 / 6.44 | 26 组 0ms KRR 最优夹爪 `4.86 mm` |
| `P5_pixel32_dec_lap_a0.01` | 闭式 KRR | ~0 ms | 9.09 | 7.09 | 0.2212 | 6.09 | 28.12 | 10.52 / 10.73 | 原始降采样像素核法泛化差 |
| `SS_SrcA_SpatialT04` (LOTO) | 38.5K / 3.93s | 0.72 ms | 5.22 | 4.32 | 0.2054 | 4.53 | **14.90** | 1.97 / 5.49 | 冻结 SigLIP Spatial-Softmax LOTO |
| `SS_SrcB_CrossSuite_Object` | 38.5K / 3.54s | 0.25 ms | 10.57 | **87.54** | 0.2564 | 13.41 | 22.87 | 12.95 / 9.74 | **跨套件桌面绝对 `Z_0` 偏移 87.5 cm 崩盘** |
| `SS_SrcC_SelfCalib_Random` | 38.5K / 2.82s | 0.19 ms | 8.69 | 11.59 | 0.9784 | 6.32 | 24.67 | 4.26 / 5.43 | 0 示范随机自标定无任务先验 |
| `SS_SrcAC_LOTO_plus_SelfCalib` | 38.5K / 3.60s | 0.68 ms | **4.79** | 3.77 | 0.3413 | 3.44 | 15.41 | 2.44 / 4.26 | **冻结视觉探针绝对天花板（4.79 cm）** |
| `SS_SrcBC_CrossSuite_plus_SelfCalib` | 38.5K / 3.92s | 0.24 ms | 8.51 | 7.98 | 1.1544 | 6.74 | 21.48 | 5.53 / 6.88 | 混合自标定压回 Z 但 XY 仍 8.51 cm |
| `CoordConv Spatial-Softmax` (0示范) | 51.2K / 12.05s | **0.104 ms** | 9.68 | 13.85 | 0.4356 | **1.54** | 21.11 | 6.49 / 8.10 | 0 示范 864 帧：夹爪极准 `1.54 mm`，XY 仍达 `9.68 cm` |

### 2.6 `PIT v1`（0 示范非对称流速度场自蒸馏）实测信号与过拟合诊断

- **配方**（`poc_pit_self_distill.py`）：冻结 100% VLM；仅用 `LIBERO-Spatial Tasks 0..4` 自采 **368 帧** 干净自 rollout（0 人类示范、0 奖励标签）；全量微调 Action Expert + state/action 投影共 **97.45M 参数**，`600 steps`（`bs=8, AdamW lr=5e-5, Cosine -> 5e-6`, 耗时 **192.1s**, 严格 FP32）。
- **核心蒸馏目标**：
  $$\mathcal{L}_{\text{PIT}} = 0.5 \cdot \| v_\theta(x_t, t \mid I_{\text{clean}}, s_{\text{clean}}) - v_{\text{teacher}}(x_t, t \mid I_{\text{clean}}, s_{\text{clean}}) \|_2^2 + 1.0 \cdot \| v_\theta(x_t, t \mid I_{\text{clean}}, s_{\text{corrupt}}) - v_{\text{teacher}}(x_t, t \mid I_{\text{clean}}, s_{\text{clean}}) \|_2^2$$
- **实测双面结果**：
  - **强机理降敏信号（白盒对比）**：
    - `grip_l`: `act6_l2` `0.3720 → 0.0987` (**-73.5%**), `grip_delta` `0.4945 → 0.0099` (**-98.0%, 50× 降敏**)
    - `zero_all`: `act6_l2` `0.4425 → 0.0760` (**-82.8%**), `grip_delta` `0.7792 → 0.0073` (**-99.1%, 106.7× 降敏**)
  - **严重过拟合遗忘（已果断止损）**：
    - 97.45M 可训练参数 vs 仅 368 帧（5 个任务）导致表征严重坍缩，严格未见 `Tasks 5..9` 上 **`clean` SR 从 `70%` 暴跌至 `5%`**。
    - 已立即止损并排队 2 分钟核查脚本 `diag_pit_ckpt.py`（检查 `use_cache=False` vs `use_cache=True` 数值对齐与已见 `T0–4` vs 未见 `T5–9` 漂移），随后切入 **`PIT v2 (LoRA)`**。

---

## 三、下一步方案：`PIT v2` 超轻低秩抗遗忘架构

1. **先完成 2 分钟 `diag_pit_ckpt.py` 根因定性**：排除 `forward_velocity(use_cache=False)` 与 `denoise_step(use_cache=True)` 之间的任何缓存路径差异，并量化 `T0–4`（已见）vs `T5–9`（未见）的动作块漂移与闭环 SR 差距。
2. **切入超轻低秩 `PIT v2 (LoRA)` 防遗忘配方**：
   - **参数容量骤降 100×**：冻结全部 Action Expert 主干权重，仅注入 `rank = 4 / 8` 轻量 LoRA（~0.3M–1.2M 参数，替代 97.45M 全量微调），并配合干净路径强锚定与权重回拉正则（L2-SP / EMA），确保 `clean` 分布流速度场几乎零漂移。
   - **扩大 0 示范自采覆盖**：保持严格零人类示范与零任务泄漏（仍不看 `Tasks 5..9` 与 `LIBERO-Object`），通过更多随机初始步长/多任务 rollout 扩充缓存帧数，并用早停验证门控监控未见帧动作保真度。
   - **顶会核心消融与扩表计划**：
     - 严格未见 `LIBERO-Spatial Tasks 5..9`（7 扰动模式 × 20–40 eps CRN 配对）；
     - 零样本跨套件 `LIBERO-Object`（跨越 87.5 cm 桌面 `Z_0` 偏移验证泛化）；
     - 多架构/多套件扩表（`SmolVLA` 4 套件 + `π0.5` 对照 + 推理零开销与白盒灵敏度前后全通道图）。

---

## 四、显式算力与经费核算

> 单价口径：`RTX 4090 ¥1.38/h` · `L40 ¥2.28/h` · `L40S ¥2.78/h` · `A100 ¥5.99/h`（自有 5090 实耗 ¥0，下表按标准云租单价折算供预算评估）。

| 阶段 | 算力耗时 | RTX 4090 (`¥1.38/h`) | L40 (`¥2.28/h`) | L40S (`¥2.78/h`) | A100 (`¥5.99/h`) | 说明 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **当前累计已耗**（600 eps Pilot + 探针基准 + 白盒 + PIT v1） | **~3.1 卡时** | **~¥4.3** | ~¥7.1 | ~¥8.6 | ~¥18.6 | 已完成问题实锤、4 条路径证伪与 PIT v1 机理验证 |
| **全量扩表预估**（PIT v2 LoRA 调优 + 4 套件跨任务/跨套件全表） | **25–45 卡时** | **¥35–¥65** | ¥57–¥103 | ¥70–¥125 | ¥150–¥270 | 面向 CoRL / NeurIPS 2027 全量显著性主表与消融 |

---

## 五、脚本与落盘结果资产索引

### 脚本目录（`C:\Users\33539\Desktop\auto\auto-research\ideas\idea05_proprio_heal\`）

| 脚本文件名 | 核心职责 | 对应落盘结果 | 状态 |
| --- | --- | --- | --- |
| `pilot_proprio_hijack.py` | 跨架构（SmolVLA vs π0.5）8 模式测试时本体劫持 CRN 闭环评测 | `results/pilot_smolvla_spatial.json`, `pilot_pi05_spatial.json`, `pilot_pi05_libero10.json`, `pilot_summary_stats.json` | ✅ 完成 (600 eps) |
| `probe_curv_landscape.py` | `-12..+12cm` 流曲率与速度离散度能量景观扫描 | `results/landscape_smolvla_xy.json` | ✅ 已证伪 TTA |
| `poc_proprio_heal.py` | 0ms 线性 Ridge 残差门控 / `state_mask` / `vis_only` 闭环 LOTO POC | `results/poc_proprio_heal_loto_v1_partial.json` | ✅ 已证伪外挂替换 |
| `bench_visual_state_probes.py` | 26 组 0ms 线性/RBF/Laplace/Matérn 视觉本体探针离线 LOTO 基准 | `results/bench_probes_loto.json` | ✅ 完成 (天花板 5.60 cm) |
| `bench_spatial_softmax_probe.py` | 冻结 SigLIP 38.5K Spatial-Softmax 跨源（LOTO/跨套件 Object/随机自标定）基准 | `results/bench_spatial_softmax.json` | ✅ 完成 (跨套件 Z=87.54 cm) |
| `probe_whitebox_and_cnn_selfcalib.py` | 9 通道白盒动作灵敏度 + 0 示范 51K CoordConv Spatial-Softmax 探针 | `results/whitebox_and_coordconv.json` | ✅ 完成 |
| `poc_pit_self_distill.py` | `PIT v1`（0 示范非对称流速度场自蒸馏，97.45M 全量微调，600 步 192.1s） | 远端 ckpt `smolvla_pit_spatial_t04.pt` + 实时白盒/闭环日志 | ⚠️ 机理成立、过拟合已止损 |
| `diag_pit_ckpt.py` | 2 分钟 ckpt 诊断：`use_cache` 路径数值一致 + 已见 T0–4 vs 未见 T5–9 漂移核查 | 排队待产出 | ⏳ 排队执行中 |
