# 具身智能 VLA AutoResearch 四线总控看板与实战经验沉淀

> **最后更新**：2026-12-09 03:08 CST  
> **数值与实验铁律**：全线默认严格 **FP32**、不擅自降精度（BF16/FP16）或替换计算库；官方对齐口径 `max_diff = 0.000000`（`agentview` + `robot0_eye_in_hand` 180° 翻转 `[::-1, ::-1]`、`replan_steps=10`、8D 状态）；单 Idea 同时最多占 2 个实验，双 RTX 5090（`4090_first_use` & `qianlei-2`）长作业统一走 `qll_gpu_queue.py`（≥3B 模型显存配额 `--vram_gb 28` 防并发 OOM）并同步登记本地 GPU 管理台。  
> **外部租卡核算单价**：`RTX 4090 24G ¥1.38/h` · `L40 48G ¥2.28/h` · `L40S 48G (24 vCPU) ¥2.78/h` · `A100 80G ¥5.99/h`（避开摩尔线程 S4000）。

---

## 一、2027 顶会投稿接力路线图（已排除 IJCAI）

| 波次 | 目标会议 | 截稿节点 | 审稿特点 | 主攻方向（已完成四线 POC 终极定级） |
|---|---|---|---|---|
| **第一波（1 月）** | **ICML 2027** | 摘要 2027-01-14 / 全文 2027-01-22 | OpenReview（拒稿默认不公开）；偏好清晰数学分解、反直觉实证、严格消融与可复现算法 | **🔥 绝对主攻：Idea ② `Ada-RTC / Flow-Stitch`**（`Spatial` 570 eps + `Object` 200 eps 双套件强胜，`π0.5 3.3B` 跨基座 + `Goal` 扩表正在双 5090 全速推进） |
| **第二波（3 月）** | **IROS 2027** | 2027-03-01 | PaperPlaza（非 OpenReview）；重视闭环安全性、0 ms 实时性与机器人部署可靠性 | **🔥 首选主攻：Idea ③ `TV-SCP / Conformal-Recovery`**（双基准 160 轨检测 + LOTO + 80 eps Bit-Exact CRN 全收官，显著正增益 `p=0.0041**`） |
| **第二波（3 月）** | **ICCV 2027** | 2027 年 3 月初 | 视觉-具身交叉强项；极爱多视角几何、零微调 TTA、视觉退化机理诊断与对比可视化 | **🔥 首选主攻：Idea ④ `GeoAnchor-VTTA`**（950 eps 全量闭环：`ASIFT-v1` `+12.5 pp / 0% 遗忘` vs `Naive Tent 0%→0%` + `ASIFT-v2` 3D 视差/视野悖论破案，下一阶段推进 `ASIFT-v3 FoV/Parallax Guard`） |
| **第三波（5–6 月）** | **NeurIPS 2027 / CoRL 2027** | 5 月中下旬 / 5 月底–6 月初 | 顶会主战场；承接前两波重磅扩表、跨基座（`SmolVLA` + `π0.5` + `OpenVLA-OFT`）及机理诊断 Track | 承接升格冲 Oral 方向 + `VAL-01`/`VAL-02` 3D 升级 + **Idea ① `Ada-VFG`**（⏸️ 降级为机理分析/轻量化微调储备线，不占 ICML 一线算力） |

---

## 二、四条 VLA 主线最终 POC 定级与算力预算总表

| 方向 | 归档摘要 | 监控 HTML（`Report-Transit`） | 当前核实硬实测战绩 | 最终定级 | 实耗 / 正式投稿总预算（4090 / L40 口径） |
|---|---|---|---|---|---|
| **Idea ② `Ada-RTC / Flow-Stitch`**<br>零反传/1-VJP 异步流分块 | [`ideas/idea02_adartc/SUMMARY.md`](../ideas/idea02_adartc/SUMMARY.md) | `autoresearch-idea02-ada-rtc-2026-12-08.html` *(待扩表后升 v2)* | • **`LIBERO-Spatial` 10 Hz 壁钟（5 波 570 eps 结题）**：0-反传 **`Ada-Flow-Blend`**（`376.7 ms, d=4.04`）达 **`SR 63.33%`**，碾压 Vanilla `53.33% (+10.0 pp)`、NeurIPS'25 `PI-RTC 50.00% (+13.3 pp, 990.3 ms, d=10.92)`，快 **`2.63×`**、边界抖动 **`-62.4%`**、EEF Jerk **`-34.3%`**；Burst 下 `Sparse-VJP-1` 达 **`66.67%`**（快 `2.38×`）。<br>• **`LIBERO-Object` 10 Hz 壁钟（Wave 6, 200 eps 正式表刚完结）**：**`Ada-Flow-Blend 90.0% (393 ms, BndJerk 0.097 全场最低 -66.4% vs PI-RTC / -29.2% vs TE)`** 再次击溃 `PI-RTC 82.0% (1020 ms, d=11.20, BndJerk 0.289 劣于 Vanilla 84.0%)`、`TE 92.0% (BndJerk 0.137)`。<br>• **正在双 5090 跑**：`qianlei-2` `π0.5 (3.3B)` 跨基座 150 eps（`Vanilla 83.3% / 273.9 ms / BndJerk 0.353` 已落盘，TE Task 00 已暴跌至 33.3%！）；`4090_first_use` `LIBERO-Goal` 200 eps 排队中。 | **🔥 强 GO（头号王牌，ICML 2027 冲刺）** | POC 实耗 **3.2 卡时（~¥4.4）**；W6 扩表 ~0.7 卡时；<br>完整投稿 **45–80 卡时**（4090: **¥65–110** / L40: ¥103–182，综合 **¥65–130**） |
| **Idea ③ `TV-SCP / Conformal-Recovery`**<br>0 ms 序列共形检测与两级自救 | [`ideas/idea03_tvscp/SUMMARY.md`](../ideas/idea03_tvscp/SUMMARY.md) | `autoresearch-idea03-conformal-recovery-2026-12-08.html` *(v1.0 终版，已验收)* | • **0 ms 离线检测（双基准 160 轨，零失败监督）**：`LIBERO-10 / Spatial` AUROC **`0.989 / 0.996`**，`@α=0.10` Emp FPR **`3.5% / 3.7% ≤ 10%`**、TPR **`92.4% / 98.5%`**；5 折 **LOTO 未见任务**：SAFE 崩至 `0.524`，纯内禀 **`Task-Agnostic 0ms TV-SCP`** 稳居 **`0.925 (L10) / 1.000 (Spatial)`**。<br>• **双基准 80 eps 严格 Bit-Exact CRN（未干预 `0/50` 差）**：`Spatial` `62.5%→70.0%→75.0% (+12.5 pp, 1.46×)`；`LIBERO-10` `47.5%→50.0% (+2.5 pp)`（`Static` 崩至 `37.5%/-10 pp`、`EarlyStop` 误杀 `30.0%/-17.5 pp, p=0.0156*`）；**合并 `55.0% → 62.5% (+7.5 pp vs Vanilla / +10.0 pp vs Static / +18.75 pp vs EarlyStop p=0.0041**)`**，BoN 调用省 **`60.9%`**。 | **🔥 强 GO（双基准 POC 收官，IROS 2027 首选）** | POC 实耗 **~5.5 卡时（~¥7.6）**；<br>完整投稿 **50–90 卡时**（4090: **¥70–125** / L40: ¥114–205，综合 **¥70–150**） |
| **Idea ④ `GeoAnchor-VTTA`**<br>零微调零遗忘视角偏移自适应 | [`ideas/idea04_viewtta/SUMMARY.md`](../ideas/idea04_viewtta/SUMMARY.md) | `autoresearch-idea04-viewpoint-tta-2026-12-08.html` *(v2.1 终版，已验收)* | • **950 eps 4 组闭环（`libero_spatial`）**：零权重纯 CPU **`ASIFT-v1`** 将 4 档偏移均值从 **`26.0% → 38.5% (+12.5 pp / 1.48×)`**（`moderate 20%→46% / 2.30×`、`severe 18%→30%`），延迟仅 `1.06×`，回切 Clean **`78.0%`（0.0% 误触发零遗忘）**；**`Naive Tent`** 崩至 **`0.0% → 0.0%`**（慢 `2.93×`）。<br>• **`ASIFT-v2` 300 eps 反直觉破案**：触发率飙至 `98.9%`、桌面 L1 误差砍近半、耗时反降至 `352 ms (0.98×)`，但 4 档均值反跌至 `30.5%`；10 任务像素级真值诊断实锤「**2D 桌面单应性与 3D 机械臂视差/视野裁切悖论**」（`valid_px` 跌至 `63.5%` 桌面切空 `26.9%`、臂区 L1 恶化至 `39.7–45.4`，而保住 `valid_px=92.2%` 的 `T07` 飙至 `100%`），直接指明 `ASIFT-v3 (FoV & Parallax Guard)` 破局路线。 | **🔥 强 GO（ICCV 2027 首选，下一步推 `ASIFT-v3`）** | POC 实耗 **~4.1 卡时（~¥5.7）**；<br>完整投稿 **55–95 卡时**（4090: ¥76–131 / L40: **¥125–217**，综合 **¥125–240**） |
| **Idea ① `Ada-VFG`**<br>反事实视觉-语言纠偏 | [`ideas/idea01_adavfg/SUMMARY.md`](../ideas/idea01_adavfg/SUMMARY.md) | `autoresearch-idea01-vla-cf-adavfg-2026-12-08.html` *(v6.0 结题分析终版，已验收)* | • **SmolVLA（5 路 450 eps）**：CoRL'26 `TF-CAG` 崩至 `F.Touch 6.7% / F.Succ 0.0%`；`Ada-VFG v2 RoPE` 达 `F.Touch 67.8% (+3.4 pp vs Vanilla / +61.1 pp 救回 TF-CAG)`、`BOWL B.Touch 3.3%`（降 5×）。<br>• **`π0.5 (3.3B)`（6 路 540 eps）**：实锤三大架构机理——① **双向 VLM 跨模态 KV 泄漏**（单前缀 `||dv||=0.029` → 双前缀 `25.5×` 至 `0.740`）；② **Quantile 噪声主导速度稀释 `11×`**（Tweedie $\hat{x}_1$ 空间复原至 `95×` 正向单调）；③ **纯免训练 CFG 流形支撑天花板**（`RAMEKIN` 全系 `0.0%`、连原版 `TF-CAG` 总 `F.Succ 22.2% < Vanilla 25.6%` 且 `B.Succ` 暴跌 `-22.3 pp`）。 | **⏸️ 次优先级 / 机理分析储备线（诚实止损，不占 ICML 主算力）** | POC 实耗 **~3.8 卡时（~¥5.2）**；已果断止损，省下 ~¥50–¥105 算力集中投入 Idea ②/③/④ |

---

## 三、VLA 实战工程与科研避坑经验（持续沉淀）

1. **大权重 VLA（≥3B）显存防撞车与启动超时铁律**：
   - `π0.5 (3.3B)` safetensors 权重 14.47 GB，MPS 并发 I/O 加载需 110–189 s，服务健康检查等待统一设 **≥480 s**；在 `qll_gpu_queue.py` 提交 `π0.5` 作业时必须显式申请 **`--vram_gb 28`**（并设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`），利用队列显存门控阻止其他小任务半路并发冲入导致 32 GB 卡 OOM。
2. **源码级机制与数学分析往往比调参高两个数量级**：
   - Idea ① 挖出 `RoPE 左移`、`openpi-cf 误清 State:`、`双向 VLM KV 泄漏 (25.5×)` 与 `Quantile Flow 噪声稀释 → Tweedie x̂₁ 解 (95×)`；Idea ② 挖出 `LeRobot 0.6.1 modeling_rtc.py:233–234` 索引 Bug 与三大挂钟定理；Idea ④ 挖出 `SigLIP 2D 位置编码假恒等` 与 `2D 平面单应性 vs 3D 机械臂视差/视野裁切悖论`。
3. **异步/流式 VLA 评测必须测「真实物理挂钟耦合延迟」**：
   - 在 `LIBERO-Spatial` 与 `LIBERO-Object` 双套件上均实证：NeurIPS'25 `Exact PI-RTC`（10 步 VJP）因 `~1000 ms` 推理延迟撞穿 10 Hz 10 步块（`d_real = 10.9–11.2`），不仅 SR 跌破 Vanilla，连边界抖动与物理 EEF Jerk 也全面劣于 Vanilla。
4. **低桌面 2D 残差 ≠ 高 3D 闭环控制成功率**：
   - Idea ④ `ASIFT-v2` 证明盲目压低桌面 2D 重投影残差（`1.1–1.5 px`）而不限制有效视野占比（`valid_px ≥ 82%`）与 3D 机械臂区视差畸变，反而会破坏视觉-本体手眼一致、令闭环 SR 反跌 `-8.0 pp`。
5. **科学止损是高产批量的生命线**：
   - Idea ① 在实测 990 eps 后看清 `π0.5` 预训练动作流形无支撑（`RAMEKIN` 全系 `0.0%`）的结构性天花板，第一时间果断降级止损，把双 RTX 5090 算力 100% 集中到 Idea ②/③/④ 三条已实锤大胜的强 GO 赛道。

---

## 四、当前在跑与下一步正式投稿扩表路线

1. **ICML 2027 第一波主攻：Idea ② `Ada-RTC / Flow-Stitch`**
   - **进行中**：`qianlei-2` 跑 `π0.5 (3.3B)` `LIBERO-Spatial` 10 Hz 真实壁钟 5 路 150 eps（`Vanilla 83.3%` 已完）；`4090_first_use` 排队 `LIBERO-Goal` 10 Hz 真实壁钟 4 路 200 eps。
   - **下一步**：补齐 `LIBERO-10 (Long)` 200 eps + `π0.5` `LIBERO-Object/Goal` + 3-seed Bootstrap 95% CI + 刷新监控页至 `v2.0` → 启动 ICML 2027 LaTeX 论文草稿。
2. **IROS 2027 第二波主攻：Idea ③ `TV-SCP / Conformal-Recovery`**
   - 扩表至 `LIBERO-Object / Goal` + `π0.5` 跨基座 0 ms 检测与两级自救验证 + 视觉/物理扰动压测。
3. **ICCV 2027 第二波主攻：Idea ④ `GeoAnchor-VTTA`**
   - 实现并验证 **`ASIFT-v3 (valid_px ≥ 82% & tbl_valid ≥ 92% + 透视阻尼 H_blend + 防跨任务传染)`** 冲击 4 档均值 `45%+`，再叠加 `<0.03%` `VisualTokenAdapter` 3D 视差消融与 `π0.5` / `LIBERO-Object` 扩表。
