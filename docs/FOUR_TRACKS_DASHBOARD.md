# 具身智能 VLA AutoResearch 四线总控看板与实战经验沉淀

> **最后更新**：2026-12-09 07:02 CST  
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
| **Idea ③ `TV-SCP / Conformal-Recovery`**<br>0 ms 序列共形检测与两级自救 | [`ideas/idea03_tvscp/SUMMARY.md`](../ideas/idea03_tvscp/SUMMARY.md) | `autoresearch-idea03-conformal-recovery-2026-12-08.html` *(v1.0 终版，已验收)* | • **0 ms 离线检测（双基准 160 轨，零失败监督）**：`LIBERO-10 / Spatial` AUROC **`0.989 / 0.996`**，`@α=0.10` Emp FPR **`3.5% / 3.7% ≤ 10%`**、TPR **`92.4% / 98.5%`**；5 折 **LOTO 未见任务**：SAFE 崩至 `0.524`，纯内禀 **`Task-Agnostic 0ms TV-SCP`** 稳居 **`0.925 (L10) / 1.000 (Spatial)`**。<br>• **双基准 80 eps 严格 Bit-Exact CRN（未干预 `0/50` 差）**：`Spatial` `62.5%→70.0%→75.0% (+12.5 pp, 1.46×)`；`LIBERO-10` `47.5%→50.0% (+2.5 pp)`（`Static` 崩至 `37.5%/-10 pp`、`EarlyStop` 误杀 `30.0%/-17.5 pp, p=0.0156*`）；**合并 `55.0% → 62.5% (+7.5 pp vs Vanilla / +10.0 pp vs Static / +18.75 pp vs EarlyStop p=0.0041**)`**，BoN 调用省 **`60.9%`**。<br>• **正在 `qianlei-2` 运行**：第 3 套件 **`LIBERO-Goal` 全套**（80 eps 采集 + 20 折 + LOTO + 6×40 eps Bit-Exact CRN 闭环，Stage 1 采集中进展过半）。 | **🔥 强 GO（IROS 2027 首选，正冲 3/4 套件扩表）** | POC 实耗 **~5.5 卡时（~¥7.6）**；<br>完整投稿 **50–90 卡时**（4090: **¥70–125** / L40: ¥114–205，综合 **¥70–150**） |
| **Idea ④ `GeoAnchor-VTTA`**<br>零微调零遗忘视角偏移自适应 | [`ideas/idea04_viewtta/SUMMARY.md`](../ideas/idea04_viewtta/SUMMARY.md) | `autoresearch-idea04-viewpoint-tta-2026-12-08.html` *(v2.2 刷新中)* | • **1,250 eps 五组全量闭环（`libero_spatial`）**：零权重纯 CPU 无阻尼 **`ASIFT-v1`** 稳居最优，4 档偏移均值 **`26.0% → 38.5% (+12.5 pp / 1.48×)`**（`Mod 20%→46% / 2.30×`, `Sev 18%→30%`, `1.06×` 延迟，回切 Clean 严格 0% 遗忘）；**`Naive Tent`** 惨烈遗忘 **`0.0% → 0.0%` (`2.93×`)**。<br>• **三代受控消融完整破案「精度–视野–透视保真三角权衡」**：`ASIFT-v2` 触发率 `98.9%` 但无视野门禁致裁切崩塌（`30.5%`, `SevNeg 20%`）；`ASIFT-v3` 加三重视野门禁大幅救活视野崩塌重灾区（`T00 25→55%`, `T01 10→30%`, `T09 30→45%`, `SevNeg 20→36%`），但过严全图 `valid_px≥0.82` 触发 `43.5–72.6%` 阻尼拉偏伤及边缘 `T06 (0%) / T07 (55%)`，均值落至 `32.0%`——实锤主线锁定 **无阻尼精确 8-DoF `ASIFT-v1`**。<br>• **已双机排队推进 ICCV 2027 扩表**：① `4090_first_use`：`SmolVLA Object + Goal` 720 eps Bit-Exact CRN；② `qianlei-2`：**`π0.5 (3.3B)` 跨基座 `Spatial` 360 eps Bit-Exact CRN**。 | **🔥 强 GO（ICCV 2027 首选，已启动双机跨套件+跨基座扩表）** | 已实耗 **~5.1 卡时（~¥7.0）**；<br>完整投稿 **55–95 卡时**（4090: ¥76–131 / L40: **¥125–217**，综合 **¥125–240**） |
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
