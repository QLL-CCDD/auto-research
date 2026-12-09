# 具身智能 VLA AutoResearch 四线总控看板与实战经验沉淀

> **最后更新**：2026-12-09 09:50 CST  
> **数值与实验铁律**：全线默认严格 **FP32**、不擅自降精度（BF16/FP16）或替换计算库；官方对齐口径 `max_diff = 0.000000`（`agentview` + `robot0_eye_in_hand` 180° 翻转 `[::-1, ::-1]`、`replan_steps=10`、8D 状态）；单 Idea 同时最多占 2 个实验，双 RTX 5090（`4090_first_use` & `qianlei-2`）长作业统一走 `qll_gpu_queue.py`（≥3B 模型显存配额 `--vram_gb 28` + 单进程常驻防并发 OOM）并同步登记本地 GPU 管理台。  
> **外部租卡核算单价**：`RTX 4090 24G ¥1.38/h` · `L40 48G ¥2.28/h` · `L40S 48G (24 vCPU) ¥2.78/h` · `A100 80G ¥5.99/h`（避开摩尔线程 S4000）。

---

## 一、2027 顶会投稿接力路线图（已排除 IJCAI）

| 波次 | 目标会议 | 截稿节点 | 审稿特点 | 主攻方向（已完成四线定级与大规模跨套件/跨基座推进） |
|---|---|---|---|---|
| **第一波（1 月）** | **ICML 2027** | 摘要 2027-01-14 / 全文 2027-01-22 | OpenReview（拒稿默认不公开）；偏好清晰数学分解、反直觉实证、严格消融与可复现算法 | **🔥 绝对主攻：Idea ② `Ada-RTC / Flow-Stitch`**（**`v2.1` 双基座 × 4/4 官方全 LIBERO 套件大满贯 1,856 eps 全部收官！** 统一合并胜 PI-RTC `+25.71 pp, p=1.87×10⁻¹²`、胜 TE `+24.64 pp, p=8.22×10⁻¹³`，跨基座对称消融实锤安全余量相变律 $H-d\ge 4$，可直接进入 LaTeX 成文 + 20 Hz 高频/多随机种子增补） |
| **第二波（3 月）** | **IROS 2027** | 2027-03-01 | PaperPlaza（非 OpenReview）；重视闭环安全性、0 ms 实时性与机器人部署可靠性 | **🔥 首选主攻：Idea ③ `TV-SCP / Conformal-Recovery`**（`LIBERO-10 + Spatial` 双基准 160 轨检测 + LOTO + 80 eps Bit-Exact CRN 已收官；**第 3 套件 `LIBERO-Goal` 全套正在 `qianlei-2` 运行中**） |
| **第二波（3 月）** | **ICCV 2027** | 2027 年 3 月初 | 视觉-具身交叉强项；极爱多视角几何、零微调 TTA、视觉退化机理诊断与对比可视化 | **🔥 首选主攻：Idea ④ `GeoAnchor-VTTA`**（**1,250 eps 三代 Rectifier 演化全部落盘**：`ASIFT-v1 38.5% (+12.5 pp)` vs `v2 30.5%` vs `v3 32.0%` vs `Naive Tent 0%/0%` 完整破案「精度–视野–透视保真三角权衡」；**跨套件 `SmolVLA Object+Goal` 720 eps 与跨基座 `π0.5 3.3B` 360 eps Bit-Exact CRN 已双机排队推进**） |
| **第三波（5–6 月）** | **NeurIPS 2027 / CoRL 2027** | 5 月中下旬 / 5 月底–6 月初 | 顶会主战场；承接前两波重磅扩表、跨基座（`SmolVLA` + `π0.5` + `OpenVLA-OFT`）及机理诊断 Track | 承接升格冲 Oral 方向 + `VAL-01`/`VAL-02` 3D 升级 + **Idea ① `Ada-VFG`**（⏸️ 降级为机理分析/轻量化微调储备线，不占 ICML 一线算力） |

---

## 二、四条 VLA 主线最新战绩、定级与算力台账

| 方向 | 归档摘要 | 监控 HTML（`Report-Transit`） | 最新核实硬实测战绩 | 最终定级 | 实耗 / 正式投稿总预算（4090 / L40 口径） |
|---|---|---|---|---|---|
| **Idea ② `Ada-RTC / Flow-Stitch`**<br>零反传/1-VJP 异步流分块 | [`ideas/idea02_adartc/SUMMARY.md`](../ideas/idea02_adartc/SUMMARY.md) | `autoresearch-idea02-ada-rtc-2026-12-08.html` *(v2.1 终版，已验收)* | • **双基座 × 4/4 全套件 10 Hz 真实挂钟大满贯（58 JSON · 1,856 eps；`n=280 paired CRN`）**：<br>  - **Unified Regime (Ours)** 合并 **`76.43% (214/280)`**，暴赢 NeurIPS'25 `Exact PI-RTC (50.71%)` **`+25.71 pp (91/19, p=1.87×10⁻¹²)`**、暴赢 `TE (51.79%)` **`+24.64 pp (84/15, p=8.22×10⁻¹³)`**，抖动狂降 **`-63.3% ~ -81.4%`**。<br>  - **`π0.5 (3.3B)` 4/4 (`n=120`)**：**`Sparse-VJP-1`（仅 `+38 ms / +8 MB`）达 `85.83%`**（最难 `Spatial 93.3% / Long 83.3%` 双超 Vanilla `+10 pp`），暴赢 `PI-RTC 39.17% (+46.67 pp, p=1.72×10⁻¹⁴, 2.28× 快)` 与 `TE 26.67% (+59.17 pp, p=1.51×10⁻¹⁹)`，边界抖动 `0.067 (-81.4%)`。<br>  - **`SmolVLA (0.45B)` 4/4 (`n=160`)**：**`Ada-Flow-Blend` (0-VJP) 达 `69.38%`**，4/4 全胜 `PI-RTC 59.38% (+10.00 pp, p=0.0293*, 2.70× 快, BndJerk -63.3%)`。<br>• **跨基座双向对称消融（安全余量相变律 $H-d\ge 4$）**：`π0.5` Wave 5 关缩窗锁定 `Fixed-H=10` 致 `Goal` 暴跌 `-16.67 pp (0/5, p=0.0625)`、两套件合并跌 `-10.00 pp`、BndJerk 恶化 `+25%`；而 `SmolVLA` Wave 9（`d=5.01`）反向暴涨 `+13.33 pp`。 | **🔥 强 GO（ICML 2027 头号王牌，主实验已全胜收官）** | 累计实耗 **~7.0 卡时（4090 口径 ~¥9.7 / 自有 5090 ¥0）**；<br>完整投稿含多随机种子/20Hz 增补 **~15–35 卡时**（原预算 ¥65–130 远未用尽） |
| **Idea ③ `TV-SCP / Conformal-Recovery`**<br>0 ms 序列共形检测与两级自救 | [`ideas/idea03_tvscp/SUMMARY.md`](../ideas/idea03_tvscp/SUMMARY.md) | `autoresearch-idea03-conformal-recovery-2026-12-08.html` *(v2.0 4/4 大满贯终版，已验收)* | • **4/4 官方全 LIBERO 套件 0 ms 离线检测大满贯（320 轨，零失败监督）**：均值 **AUROC = `0.9940`**（`Spatial 0.9964 / Object 1.0000 满分 / Goal 0.9907 / LIBERO-10 0.9890`），**4/4 严守 `Emp FPR ≤ 10%`（均 `4.75%` vs Frame-Conformal `38.24%` 全违约）**；**4/4 未见新任务 LOTO 均值 `0.974`**（`1.000 / 0.993 / 0.978 / 0.925` vs SAFE `FPR 72–100%` 崩塌）。<br>• **4/4 在线 160 eps Bit-Exact CRN 大满贯（未干预严格 `0/149` 差）**：**`Ours Full Two-Tier 74.38% (119/160)`** 暴赢 `Static 59.38%` **`+15.00 pp (35W/11L, p=0.000536***)`**、暴赢 `Early-Stop 61.88%` **`+12.50 pp (30W/10L, p=0.0022**)`**、`+3.75 pp vs Vanilla (70.62%)`，省 **`63.8%`** BoN 调用；在 `Goal` 上反超 `1.92× Always-BoN (77.5%)` 达 **`+7.5 pp (85.0%)`**；在 `Object` 上救活 `4/4` 全部失败轨并暴赢 Static `+25.0 pp (p=0.0034**)`。<br>• **下一步**：在 `qianlei-2` 启动 **`π0.5 (3.3B)` 跨基座 0 ms 检测与两级自救**，冲刺双基座 × 4/4 大满贯。 | **🔥 强 GO（IROS 2027 & NeurIPS 2027 双料王牌，4/4 大满贯已收官！）** | 累计实耗 **~7.0 卡时（4090 口径 ~¥9.7 / 自有 5090 ¥0）**；<br>完整投稿含 `π0.5` 跨基座仅需 ~15–30 卡时（原预算 ¥70–150 远未用尽） |
| **Idea ④ `GeoAnchor-VTTA`**<br>零微调零遗忘视角偏移自适应 | [`ideas/idea04_viewtta/SUMMARY.md`](../ideas/idea04_viewtta/SUMMARY.md) | `autoresearch-idea04-viewpoint-tta-2026-12-08.html` *(v2.2，已验收)* | • **SmolVLA `Spatial` 1,250 eps 三代演化闭环**：无阻尼 **`ASIFT-v1`** 4 档偏移均值 **`26.0% → 38.5% (+12.5 pp / 1.48×)`**（`Mod 20%→46%`、回切 Clean 0% 遗忘），对比 **`Naive Tent 0.0% → 0.0%` (`2.93×`)** 与 `v2 (30.5%) / v3 (32.0%)` 实锤「精度–视野–透视保真三角权衡」。<br>• **重大跨基座边界实测（`π0.5 3.3B Spatial`, 360 eps Bit-Exact CRN 已落盘）**：`π0.5` 原生抗偏极强（4 档 **`80.83%`**，`Clean 96.7% == 回切 96.7%`），强加 2D 平面单应性 `ASIFT-v1` 反伤至 **`60.00% (-20.83 pp, 6W/31L, p=4.1×10⁻⁵)`**——揭示 **“Scaling Breaks 2D Planar Rectification”** 跨基座相变边界。<br>• **正在 `4090_first_use` 运行**：修复地板场景 `cam_perturb.py` 后的 `SmolVLA Object + Goal` 720 eps Bit-Exact CRN（`Object Vanilla` 已出合理退化：`93.3% → 63.3% → 60.0%`）。 | **⚠️ 分级推进（ICCV 2027 诊断+3D 升级线；双机主算力优先保 Idea ②/③ 双基座大满贯）** | 已实耗 **~6.1 卡时（~¥8.4）**；<br>完整投稿 **55–95 卡时**（综合 ¥125–240） |
| **Idea ① `Ada-VFG`**<br>反事实视觉-语言纠偏 | [`ideas/idea01_adavfg/SUMMARY.md`](../ideas/idea01_adavfg/SUMMARY.md) | `autoresearch-idea01-vla-cf-adavfg-2026-12-08.html` *(v6.0 结题分析终版，已验收)* | • **SmolVLA（5 路 450 eps）**：救回 CoRL'26 `TF-CAG` 崩塌 `+61.1 pp`，`F.Touch 67.8%` 反超 Vanilla，`BOWL B.Touch 3.3%` 降 5×。<br>• **`π0.5 (3.3B)`（6 路 540 eps）**：实锤三大架构机理——① **双向 VLM 跨模态 KV 泄漏 (`25.5×`)**；② **Quantile 噪声主导速度稀释 (`11×` → Tweedie $\hat{x}_1$ 空间 `95×` 复原)**；③ **纯免训练 CFG 流形支撑天花板**（`RAMEKIN` 全系 `0.0%`、原版 `TF-CAG` 总 `F.Succ 22.2% < Vanilla 25.6%`）。 | **⏸️ 次优先级 / 机理分析储备线（诚实止损，不占 ICML 主算力）** | POC 实耗 **~3.8 卡时（~¥5.2）**；已果断止损，省下 ~¥50–¥105 算力集中投入 Idea ②/③/④ |

---

## 三、VLA 实战工程与科研避坑经验（持续沉淀）

1. **大权重 VLA（≥3B）显存防撞车与单进程常驻铁律**：
   - `π0.5 (3.3B)` 权重 14.47 GB，MPS 并发加载需 110–189 s；在 `qll_gpu_queue.py` 提交作业须显式设 **`--vram_gb 28`**（严禁 `>=29`，因 `min_vram_margin_gib=3.0` 会触发死锁！）+ `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，并尽量使用**单进程常驻显存连跑多模式**（`--batch-specs` / `--modes vanilla,asift_v1`），彻底根治子进程切换间隙被并发进程抢显存 OOM。
2. **`tyro` CLI 入口与每回合隔离 CRN 铁律**：
   - dataclass CLI 必须用 `main(tyro.cli(Args))`（而非 `tyro.cli(main)`，否则会多出 `--args.` 前缀）且参数名传连字符 `--task-suite-name`；
   - 所有闭环对比脚本均应实行每回合独立种子隔离（`ep_seed = seed*10000 + task_id*100 + ep_idx`），既可对 `vanilla` vs `ours` 做逐回合精确 McNemar 检验，又可确保 `clean` vs `clean_return` 零遗忘检验严格逐位无 RNG 漂移。
3. **源码级机制与双向对称消融是顶会高分核心壁垒**：
   - Idea ① 挖出 `RoPE 左移`、`openpi-cf 误清 State:`、`双向 VLM KV 泄漏 (25.5×)` 与 `Tweedie x̂₁ 解 (95×)`；Idea ② 挖出 `LeRobot 0.6.1 modeling_rtc.py:233–234` Bug、双基座统一部署 2D 相图及跨基座对称消融安全余量相变律 $H-d\ge 4$；Idea ④ 挖出 `SigLIP 2D 位置编码假恒等` 及三代受控演化的「精度–视野–透视保真三角权衡」。
4. **科学止损是高产批量的生命线**：
   - Idea ① 实测 990 eps 后看清 `π0.5` 流形支撑天花板果断降级止损，把双 RTX 5090 算力 100% 集中到 Idea ②/③/④ 三条已实锤大胜的强 GO 赛道。

---

## 四、当前双 RTX 5090 在跑与下一步顶会推进节奏

| 节点 | 当前在跑 / 排队任务 | 目标顶会 | 下一步衔接 |
|---|---|---|---|
| **`qianlei-2`** | ① **运行中**：Idea ③ `d3_goal_full_v2` (`LIBERO-Goal` 80 轨检测 + LOTO + 6×40 eps CRN，预计 ~07:32 CST)<br>② **排队中**：Idea ④ `d4_pi05_spatial_viewtta` (`π0.5 3.3B` 跨基座 6 阶段 360 eps Bit-Exact CRN，开跑后 ~45 min) | IROS 2027<br>ICCV 2027 | 完成后补 Idea ③ `LIBERO-Object` + `π0.5` 检测，以及 Idea ② `π0.5 20 Hz` 高频壁钟与 3-seed 稳定性 |
| **`4090_first_use`** | **排队中**：Idea ④ `d4_smolvla_obj_goal_crn` (`SmolVLA Object + Goal` 双新套件 720 eps Bit-Exact CRN) | ICCV 2027 | 完成后补 Idea ③ `LIBERO-Object` 全套与 Idea ② `20 Hz` 高频壁钟对照，并启动 **ICML 2027 Idea ② LaTeX 论文初稿** |
