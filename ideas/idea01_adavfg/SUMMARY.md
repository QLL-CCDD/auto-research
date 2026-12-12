> ⛔ **[SAC 法医止损声明 (L0 / FALS-02)]** 本课题已正式科学止损结题（纠正旧文“⏸️ 次优先级储备”）：990 eps 实测证实 `π0.5` 双向 VLM KV 泄漏 `98.2% (25.5×)` 且 `RAMEKIN` 180/180 零支撑，推理期无解，严禁重启；详见 [`docs/FALSIFICATION_LESSONS.md`](../../docs/FALSIFICATION_LESSONS.md) `FALS-02`。

# Idea 01：Ada-VFG（Adaptive Velocity-Field Guidance）结题分析与归档摘要

> **战略定档**：⏸️ **次优先级 / 机理分析储备线（不占用 ICML 2027 第一波主算力）**  
> **归档来源**：`4090_first_use:/root/autodl-tmp/vla_shared/exp_d1_cf/` 与 `qianlei-2:/root/autodl-tmp/vla_shared/exp_d1_cf/runs/`  
> **结题日期**：2026-12-09（初版归档 2026-12-08）  
> **实测规模**：SmolVLA-LIBERO (0.45B) 5 路 × 90 eps = **450 eps** + $\pi_{0.5}$-LIBERO (3.3B) 6 路 × 90 eps = **540 eps**（外加 `d1_pi05_sanity.json` 3/3 = 100% 官方对齐校验）= **990 eps 完整跨基座实测**（实耗 **~3.8 卡时**，4090 口径 **~¥5.2**）  
> **核心结论**：在 SmolVLA 上 `Ada-VFG v2` 彻底救回 CoRL'26 基线 `TF-CAG` 的崩塌（`F.Touch 6.7% → 67.8% / +61.1 pp`）并压低黑碗误触 **5×**；但在强基座 $\pi_{0.5}$ 上，Wave 3–5 全量实验与源码诊断揭示了**双向 VLM 跨模态 KV 泄漏**、**Flow 速度噪声稀释（Tweedie $\hat{x}_1$ 尺度不变解）**以及纯免训练推理期 CFG 无法逾越的**「流形支撑天花板」**（`RAMEKIN` 全系 6 路均为 `0.0%/0.0%`，连 CoRL'26 原版 `TF-CAG` 总 `F.Succ` 亦较 Vanilla 倒跌 `-3.4 pp`）。诚实止损收口，沉淀为高含金量机理分析储备线。

---

## 1. SmolVLA-LIBERO (0.45B) 完整 5 路战绩（`libero_cf_spatial`，90 eps/路，共 450 eps）

所有数值均逐位核验自本地 `results/*.json`（`seed=7`，`resize=256`，`replan_steps=10`，`use_custom_conditions=true`，FP32）：

| 结果文件 (`results/`) | 方法 | 核心配置 | Std SR | ALL F.Succ | ALL F.Touch | XOBJ F.Touch | BOWL FS / BT | ALL B.Touch | 推理均时 / P95 (ms) | 相对开销 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [`d1_cf_spatial_vanilla.json`](results/d1_cf_spatial_vanilla.json) | Vanilla | `w=1.0` | 3.3% (3/90) | **16.7%** (15/90) | 64.4% (58/90) | 46.7% (28/60) | **50.0%** / 16.7% | 27.8% (25/90) | **353.2** / 380.5 | 1.00× |
| [`d1_cf_spatial_tfcag_w2.json`](results/d1_cf_spatial_tfcag_w2.json) | TF-CAG (CoRL'26) | `w=2.0`, 端点动作外推 | 0.0% (0/90) | 0.0% (0/90) | 6.7% (6/90) | 1.7% (1/60) | 0.0% / 30.0% | 18.9% (17/90) | 633.3 / 668.6 | 1.79× |
| [`d1_cf_spatial_kv_vfg_early.json`](results/d1_cf_spatial_kv_vfg_early.json) | KV-VFG-Early | 单前缀 KV + `w=1.6, t≥0.5, linear` | 3.3% (3/90) | 8.9% (8/90) | 64.4% (58/90) | 46.7% (28/60) | 26.7% / 6.7% | **22.2%** (20/90) | 512.6 / 561.2 | 1.45× |
| [`d1_cf_spatial_ada_vfg.json`](results/d1_cf_spatial_ada_vfg.json) | Ada-VFG (v1) | 单前缀 KV + `w=2.0, t≥0.5, linear` (旧 RoPE) | 3.3% (3/90) | 11.1% (10/90) | 61.1% (55/90) | 41.7% (25/60) | 33.3% / 6.7% | 25.6% (23/90) | 537.9 / 573.0 | 1.52× |
| [`d1_cf_spatial_ada_vfg_v2_rope.json`](results/d1_cf_spatial_ada_vfg_v2_rope.json) | **Ada-VFG (v2 RoPE)** | 单前缀 KV + RoPE 锚定 + 前 3 步 `t≥0.7` (`w=2.2, const, rot=0.5`) | 3.3% (3/90) | 11.1% (10/90) | **67.8%** (61/90) | **53.3%** (32/60) | 33.3% / **3.3%** | **22.2%** (20/90) | 465.7 / 500.1 | **1.32×** (-26.5%) |

- **SmolVLA 小结**：`Ada-VFG v2` 较 CoRL'26 原版 `TF-CAG` 救回 **`+61.1 pp` `F.Touch`**、提速 **`26.5%` (1.36×)**；较 `Vanilla` 提升 **`ALL F.Touch +3.4 pp`**、**`XOBJ F.Touch +6.6 pp`**，并将 `BOWL B.Touch` 压缩 **5×**（`16.7% → 3.3%`，`T12 F.Succ 16.7% → 50.0%`）。

---

## 2. $\pi_{0.5}$-LIBERO (3.3B) Wave 3 / 4 / 5 完整 6 路实测（90 eps/路，共 540 eps + 3 eps 冒烟）

所有数值均逐位核验自本地 `results/d1_pi05_*.json` 与配套 `*_server.log`（`pi05_libero_base`，`resize=224`，`replan=10`，`seed=7`，FP32，离线 SentencePiece + OpenPI `norm_stats.json`）：

### 2.1 总览对照表

| 波次与方法 | 结果文件 (`results/`) | 核心配置 | Std SR (=B.Succ) | ALL F.Touch | ALL F.Succ | ALL B.Touch | ALL B.Succ | Server Log (`avg_conflict` / `avg_weff`) | 均时 / P95 (ms) | 相对开销 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sanity 冒烟 | [`d1_pi05_sanity.json`](results/d1_pi05_sanity.json) | `libero_spatial` T00 `vanilla` (3 eps, 21.3 s) | **100.0%** (3/3) | — | — | — | — | — | 270.5 / 285.3 | — |
| W3 Vanilla | [`d1_pi05_cf_vanilla.json`](results/d1_pi05_cf_vanilla.json) | 原版 $\pi_{0.5}$ (`w=1.0`) — 精准复现原论文 `24.4%` | 55.6% (50/90) | 38.9% (35/90) | **25.6%** (23/90) | 60.0% (54/90) | 55.6% (50/90) | — | **253.3** / 262.9 | 1.00× |
| W3 TF-CAG w=2.0 | [`d1_pi05_cf_tfcag_w2.json`](results/d1_pi05_cf_tfcag_w2.json) | CoRL'26 原版双前缀端点外推 (`w=2.0`) | 33.3% (30/90) | **53.3%** (48/90) | 22.2% (20/90) | **50.0%** (45/90) | **33.3%** (30/90) | — | 498.9 / 514.4 | 1.97× |
| W3 Single-Prefix Ada-VFG | [`d1_pi05_cf_ada_vfg.json`](results/d1_pi05_cf_ada_vfg.json) | 单前缀 KV + 保 State + `w=2.0, t≥0.6, cos` | 55.6% (50/90) | 42.2% (38/90) | 23.3% (21/90) | 57.8% (52/90) | 55.6% (50/90) | `0.000` / `1.12` | 335.9 / 350.1 | 1.33× |
| W4 Dual v-space Ada-VFG (State-Pres) | [`d1_pi05_cf_dual_ada_vfg.json`](results/d1_pi05_cf_dual_ada_vfg.json) | 双前缀 + 保 State + `w=2.2, t≥0.6, cos, τ=0.02` | 56.7% (51/90) | 40.0% (36/90) | 22.2% (20/90) | 62.2% (56/90) | 56.7% (51/90) | `0.003` / `1.18` *(末段 0.004/1.19)* | 454.7 / 591.0 | 1.80× |
| W4 Dual v-space No-State Ablation | [`d1_pi05_cf_dual_ada_vfg_nostate.json`](results/d1_pi05_cf_dual_ada_vfg_nostate.json) | 双前缀 + **清 State** + `w=2.2, t≥0.6, cos, τ=0.02` | 55.6% (50/90) | 40.0% (36/90) | **25.6%** (23/90) | 61.1% (55/90) | 55.6% (50/90) | `0.006` / `1.20` *(中段 0.004)* | 433.1 / 574.8 | 1.71× |
| **W5 Dual Tweedie $\hat{x}_1$-Ada-VFG** | [`d1_pi05_cf_x1_ada_vfg.json`](results/d1_pi05_cf_x1_ada_vfg.json) | **双前缀 + 保 State + `x1_rel_l2`, `w=2.8, t≥0.2, τ=0.25`** | 48.9% (44/90) | 41.1% (37/90) | 24.4% (22/90) | 57.8% (52/90) | 48.9% (44/90) | **`0.286`** *(95×)* / **`1.48`** | 455.9 / 467.0 | 1.80× |

### 2.2 $\pi_{0.5}$ 按目标物体分类拆解表（`BOWL` / `COOKIE` / `RAMEKIN` 各 5 题 = 30 eps）

| 方法 | `BOWL` (30 eps)<br>FT / FS / BT / BS | `COOKIE` (30 eps)<br>FT / FS / BT / BS | `RAMEKIN` (30 eps)<br>FT / FS / BT / BS | `XOBJ` (60 eps)<br>FT / FS / BT / BS | 关键任务亮点 / 痛点 |
|---|---:|---:|---:|---:|---|
| W3 Vanilla | 53.3 / 43.3 / 50.0 / 46.7 | 63.3 / **33.3** / 43.3 / 43.3 | **0.0 / 0.0** / 86.7 / 76.7 | 31.7 / **16.7** / 65.0 / 60.0 | T08 COOKIE `83.3/83.3`；RAMEKIN 零支撑 |
| W3 TF-CAG w=2.0 | **80.0 / 50.0** / 50.0 / 23.3 | **80.0** / **16.7↓** / 26.7 / 13.3 | **0.0 / 0.0** / 73.3 / 63.3 | **40.0** / 8.3 / 50.0 / 38.3 | COOKIE 触碰飙升却抓成腰斩（`-16.6 pp`），总 `B.Succ -22.3 pp` |
| W3 Single-Prefix Ada-VFG | 56.7 / 46.7 / 50.0 / 46.7 | 70.0 / 23.3 / 40.0 / 40.0 | **0.0 / 0.0** / 83.3 / 80.0 | 35.0 / 11.7 / 61.7 / 60.0 | 受跨模态 KV 泄漏影响退化近 Vanilla（`avg_conflict=0.000`） |
| W4 Dual v-space (State-Pres) | 53.3 / 43.3 / 56.7 / 53.3 | 66.7 / 23.3 / 46.7 / 43.3 | **0.0 / 0.0** / 83.3 / 73.3 | 33.3 / 11.7 / 65.0 / 58.3 | 速度空间噪声稀释使门控失活（`avg_conflict=0.003`） |
| W4 Dual v-space (No-State) | 53.3 / 43.3 / 60.0 / 50.0 | 66.7 / **33.3** / 40.0 / 40.0 | **0.0 / 0.0** / 83.3 / 76.7 | 33.3 / **16.7** / 61.7 / 58.3 | 门控失活下与 Vanilla 几乎同分（`25.6%`） |
| **W5 Dual Tweedie $\hat{x}_1$-Ada-VFG** | 53.3 / **50.0** / 50.0 / 46.7 | 70.0 / 23.3 / 40.0 / 33.3 | **0.0 / 0.0** / 83.3 / 66.7 | 35.0 / 11.7 / 61.7 / 50.0 | **`T06/T12` 双双 `100%/100%`（`B.Succ 0%`）**，`BOWL` 转化率 `93.8%` |

---

## 3. 三大高含金量架构机理发现

1. **机理一：双向 VLM 跨模态 KV 泄漏（Cross-Modal KV Leakage）**
   - 在 $\pi_{0.5}$（PaliGemma-3B 18 层双向自注意力 `att_masks=0`）中，单前缀 prefill 阶段已将 **98.2%** 的任务语义写入图像 Token 的 KV 缓存；单前缀去噪时掩码语言 KV 仅产生极微弱动作速度差 `||dv|| = 0.029`（`x1_relL2 = 1.8%`），在线日志 `avg_conflict = 0.000, avg_weff = 1.12`。
   - 切换为双前缀隔离 prefill 后，`||dv||` 立即暴涨 **25.5×** 至 `0.740`（`x1_relL2 = 69.3%`）。
   - **附带源码审计双陷阱**：`openpi-cf` 原版 `TF-CAG` 误清了 $\pi_{0.5}$ 文本提示中的本体 `State:` token，且直接掩码语言会导致动作后缀 RoPE `position_ids` 整体左移 12–20 位（v2 服务端已通过 `--preserve_state_tokens` 与 `--preserve_rope_pos` 修复）。

2. **机理二：Flow-Matching 噪声主导速度稀释与 Tweedie $\hat{x}_1$ 尺度不变解**
   - $\pi_{0.5}$ 采用 Quantile 归一化，动作幅值远小于标准高斯噪声 $x_0 \sim \mathcal{N}(0, I)$，导致流匹配速度 $v = x_1 - x_0$ 在高噪决策早期被共同项 $-x_0$ 主导；速度空间余弦冲突被稀释 **11×** 且呈**反向单调**（$t=1.0$: `v_conf = 0.0026` → $t=0.1$: `0.0208`），使 Wave 4 双前缀 v-space 在线 `avg_conflict` 仍仅为 `0.003`（`avg_weff = 1.18`）。
   - 改用 **Tweedie 一步洁净预测** $\hat{x}_1 = x_t - t v$ 解析抵消共同噪声 $x_0$ 后，冲突恢复**正向单调**（$t=1.0$: `x1_conf = 0.0288 / x1_relL2 = 0.693` → $t=0.1$: `0.0012 / 0.097`），Wave 5 在线 `avg_conflict` 放大 **95×** 至 **`0.286`**（`avg_weff = 1.48`），在有支撑的 `BOWL` 上将 `F.Succ` 推至全系最高 `50.0%`（`T06/T12` 双双 `100%/100%`）。

3. **机理三：纯免训练推理期 CFG 的「流形支撑天花板（Manifold Support Ceiling）」**
   - 推理期 CFG 只能重加权基座条件分布中**已存在非零概率支撑**的动作模态，无法在零支撑区凭空合成新抓取技能。
   - 在 $\pi_{0.5}$ 上，占基准 1/3 的 `RAMEKIN`（5 题 30 eps）全系 6 路方法（含 CoRL'26 原版 `TF-CAG` 与 Tweedie $\hat{x}_1$）均为 **`0.0% F.Touch / 0.0% F.Succ`**（180 eps 无一破零）；在半支撑的 `COOKIE` 上，强引导虽将 `F.Touch` 拉升至 `80.0%`，却把动作外推出抓取流形致使 `F.Succ` 从 `33.3%` 腰斩至 `16.7%`，最终导致连 CoRL'26 Spotlight 原版 `TF-CAG` 在总 `F.Succ` 上都较 Vanilla 倒跌 **`-3.4 pp`**（`22.2% vs 25.6%`）且 `B.Succ` 暴跌 **`-22.3 pp`**（`33.3% vs 55.6%`）。

---

## 4. 战略定档与算力收口

- **正式定档**：**⏸️ 次优先级 / 机理分析储备线（不占用 ICML 2027 第一波主算力）**。
- **算力与经费账单**：12 份 JSON 累计评测墙钟 `14,807.8 s`（`4.11 h`），叠加 SmolVLA 双路 MPS 并发实际占卡 **~3.8 卡时**（外租 4090 ¥1.38/h 口径 **~¥5.2**，实际在现有双 RTX 5090 零额外支出完成）；果断止损避免继续投入原 3 基座预算（`30–55 卡时 / ¥55–¥110`）。
- **未来重激活条件（二选一）**：
  1. **突破流形天花板方向**：转向轻量化反事实 LoRA 微调或测试时多候选重排（Best-of-N + 验证器），从根源补齐 `RAMEKIN` 零支撑模态；
  2. **诊断分析论文方向**：围绕上述三大跨基座架构机理，定位 **NeurIPS / CoRL 机理诊断与分析 Track**。

---

## 5. 目录与核心脚本清单

| 文件 | 大小 | 职责说明 |
|---|---:|---|
| [`serve_d1_vfg.py`](serve_d1_vfg.py) | 39.7 KB | **主策略服务端（v2）**：统一支持 `smolvla` 与 `pi05` 双基座，实现 `vanilla` / `tf_cag` / `vfg_dual` / `kv_vfg` / `kv_vfg_early` / `ada_vfg` 六种模式，内置 `--use_dual_prefix_in_ada`、`--conflict_mode {cos,rel_l2,x1_cos,x1_rel_l2}`（含 Tweedie $\hat{x}_1$）、`--preserve_state_tokens`、`--preserve_rope_pos`、`--rot_scale` 与 `--protect_gripper`。 |
| [`serve_lerobot_vfg.py`](serve_lerobot_vfg.py) | 19.9 KB | 初版 LeRobot VFG WebSocket 服务端（SmolVLA Wave 1–2 早期版本）。 |
| [`eval_cf_fast.py`](eval_cf_fast.py) | 13.1 KB | 高速无视频 I/O 的 `libero_cf_spatial` / LIBERO 评测客户端，与 `VLA-CF/eval/main_cf.py` 物理与条件判定逐位对齐。 |
| [`run_d1_v2.sh`](run_d1_v2.sh) | 1.8 KB | v2 端到端启动脚本（`serve_d1_vfg.py` + `eval_cf_fast.py` + `trap cleanup`）。 |
| [`run_d1.sh`](run_d1.sh) | 1.9 KB | v1 启动脚本（`serve_lerobot_vfg.py` + `eval_cf_fast.py`）。 |
| [`run_vla_cf_exp.sh`](run_vla_cf_exp.sh) | 3.4 KB | 早期共享实验包装脚本（自动写入 `.libero/config.yaml`）。 |
| [`results/`](results/) | 16 文件 | 12 份全量评测 JSON（SmolVLA 5 路 + $\pi_{0.5}$ 6 路 + 冒烟 1 路）与 4 份 $\pi_{0.5}$ Ada-VFG 服务端统计日志。 |

---

## 6. 复现命令（远端 GPU 节点）

```bash
# 1) SmolVLA Ada-VFG v2 (单前缀 KV + RoPE 锚定 + rot_scale=0.5)
bash /root/autodl-tmp/vla_shared/exp_d1_cf/run_d1_v2.sh \
  d1_cf_spatial_ada_vfg_v2_rope 8102 libero_cf_spatial 6 256 10 \
  --model_type smolvla \
  --model_path /root/autodl-tmp/vla_shared/models/smolvla_libero \
  --mode ada_vfg --guidance_scale 2.2 --t_cutoff 0.7 --schedule const \
  --protect_gripper --rot_scale 0.5 --preserve_rope_pos

# 2) Pi0.5 Vanilla 反事实基线
bash /root/autodl-tmp/vla_shared/exp_d1_cf/run_d1_v2.sh \
  d1_pi05_cf_vanilla 8108 libero_cf_spatial 6 224 10 \
  --model_type pi05 \
  --model_path /root/autodl-tmp/vla_shared/models/pi05_libero_base \
  --mode vanilla --guidance_scale 1.0 --preserve_state_tokens --preserve_rope_pos

# 3) Pi0.5 Wave 5 Dual-Prefix Tweedie x1-Ada-VFG (State-Preserving)
bash /root/autodl-tmp/vla_shared/exp_d1_cf/run_d1_v2.sh \
  d1_pi05_cf_x1_ada_vfg 8113 libero_cf_spatial 6 224 10 \
  --model_type pi05 \
  --model_path /root/autodl-tmp/vla_shared/models/pi05_libero_base \
  --mode ada_vfg --guidance_scale 2.8 --t_cutoff 0.2 --schedule linear \
  --protect_gripper --rot_scale 0.5 --use_dual_prefix_in_ada \
  --conflict_mode x1_rel_l2 --conflict_tau 0.25 --conflict_temp 0.12 \
  --preserve_state_tokens --preserve_rope_pos
```
