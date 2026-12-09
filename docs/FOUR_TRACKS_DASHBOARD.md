# 具身智能 VLA AutoResearch 四线总控看板与实战经验沉淀

> **最后更新**：2026-12-09 10:35 CST  
> **数值与实验铁律**：全线默认严格 **FP32**、不擅自降精度（BF16/FP16）或替换计算库；官方对齐口径 `max_diff = 0.000000`（`agentview` + `robot0_eye_in_hand` 180° 翻转 `[::-1, ::-1]`、`replan_steps=10`、8D 状态）；单 Idea 同时最多占 2 个实验，双 RTX 5090（`4090_first_use` & `qianlei-2`）长作业统一走 `qll_gpu_queue.py`（≥3B 模型显存配额 `--vram_gb 28` + 单进程常驻防并发 OOM）并同步登记本地 GPU 管理台。  
> **外部租卡核算单价**：`RTX 4090 24G ¥1.38/h` · `L40 48G ¥2.28/h` · `L40S 48G (24 vCPU) ¥2.78/h` · `A100 80G ¥5.99/h`（避开摩尔线程 S4000）。

---

## 一、2027 顶会投稿接力路线图（已排除 IJCAI）

| 波次 | 目标会议 | 截稿节点 | 审稿特点 | 主攻方向（已完成四线定级，双王牌全速冲刺正式成文） |
|---|---|---|---|---|
| **第一波（1 月）** | **ICML 2027** | 摘要 2027-01-14 / 全文 2027-01-22 | OpenReview（拒稿默认不公开）；偏好清晰数学分解、反直觉实证、严格消融与可复现算法 | **🔥 绝对主攻：Idea ② `Ada-RTC / Flow-Stitch`**（**双基座 × 4/4 大满贯 + `π0.5 20 Hz` 压力测试 + `π0.5 3-Seed` 全部落盘！** `20 Hz` 下 `Exact PI-RTC` **0.0% 彻底归零**，`Sparse-VJP-1` 稳守 `50.0% (+50 pp, p=6.1×10⁻⁵)` 且 BndJerk `-76.5%`；3-Seed `86.7% ± 6.7%` 暴赢 PI-RTC `+55.6 pp (p=8.1×10⁻¹³)`；`SmolVLA 20 Hz + 3-Seed` 正在 `4090_first_use` 最后收口；**ICML 2027 LaTeX 论文初稿 + 定理证明附录 + 3 张矢量 PDF 主图已落地**） |
| **第二波（3 月）** | **IROS 2027** | 2027-03-01 | PaperPlaza（非 OpenReview）；重视闭环安全性、0 ms 实时性与机器人部署可靠性 | **🔥 首选主攻：Idea ③ `TV-SCP / Conformal-Recovery`**（**SmolVLA 4/4 官方全 LIBERO 套件大满贯 100% 验收落盘！** 0 ms 离线 AUROC `0.9940` / 4/4 严守 `FPR ≤ 10%` / LOTO `0.974` / 闭环 160 eps 暴赢 Static `+15.0 pp (p=0.00054)`；**`π0.5 (3.3B)` 跨基座 `LIBERO-10` 已在 `qianlei-2` 无报错顺利跑出 `Task 00 = 100% (8/8)`**；**IROS/NeurIPS LaTeX 论文初稿 + 矢量图已落地**） |
| **第三波（5–6 月）** | **NeurIPS 2027 / CoRL 2027 / ICCV 2027** | 3–6 月 | 顶会主战场；承接双基座升格稿 + 新孵化第 3 支强 GO 方向 | 承接 Idea ③ 双基座升格版冲 NeurIPS 2027 + 基于 Idea ④ 失效反例孵化的真 3D 视角鲁棒或新低算力强现象方向；**Idea ① & Idea ④** 均已完成科学止损与机理诊断结题，不浪费主算力 |

---

## 二、四条 VLA 主线最新战绩、定级与算力台账

| 方向 | 归档与论文资产 | 监控 HTML（`Report-Transit`） | 最新核实硬实测战绩 | 最终定级 | 实耗 / 正式投稿总预算（4090 口径） |
|---|---|---|---|---|---|
| **Idea ② `Ada-RTC / Flow-Stitch`**<br>零反传/1-VJP 异步流分块 | [`SUMMARY.md`](../ideas/idea02_adartc/SUMMARY.md)<br>[`manuscript_icml2027/main.tex`](../ideas/idea02_adartc/manuscript_icml2027/main.tex) | `autoresearch-idea02-ada-rtc-2026-12-08.html` *(v2.1，待 SmolVLA W10 完工升 v2.2 封箱终版)* | • **10 Hz 双基座 × 4/4 大满贯 (`n=280 paired CRN`)**：**Unified Regime `76.43%`** 暴赢 `Exact PI-RTC 50.71% (+25.71 pp, p=1.87×10⁻¹²)` 与 `TE 51.79% (+24.64 pp, p=8.22×10⁻¹³)`，边界抖动 `-63.3% ~ -81.4%`。<br>• **`π0.5 (3.3B)` 20 Hz 高频壁钟 (`n=30`)**：`Exact PI-RTC` **`0.0% (0/30)` 彻底团灭归零**（`d=14.94 > H`），`TE 6.7%`，**`Sparse-VJP-1` 稳守 `50.0%`（`+50.0 pp, p=6.10×10⁻⁵`，`BndJerk 0.110, -76.5%`）**。<br>• **`π0.5 (3.3B)` 3-Seed (`7/42/123, n=90`)**：**`Sparse-VJP-1 86.67% ± 6.67% (78/90)`** 暴赢 `PI-RTC 31.11% ± 13.47% (+55.56 pp, 53W/3L, p=8.14×10⁻¹³)` 并反超 `Vanilla 85.56% ± 6.94% (+1.11 pp)` 且边界抖动降 `-76.4%`。<br>• **正在收官**：`SmolVLA 20 Hz + 3-Seed` 在 `4090_first_use` 跑中（`20 Hz Vanilla 60.0% / TE 63.3% / PI-RTC Task00 0.0% @ 1022 ms`）。 | **🔥 强 GO（ICML 2027 头号王牌，论文初稿与矢量图已就绪！）** | 累计实耗 **~8.5 卡时（4090 ~¥11.7 / 自有 5090 ¥0）**；全封箱预计 ~9.5 卡时（原预算 ¥65–130 仅用 1/6！） |
| **Idea ③ `TV-SCP / Conformal-Recovery`**<br>0 ms 序列共形检测与两级自救 | [`SUMMARY.md`](../ideas/idea03_tvscp/SUMMARY.md)<br>[`manuscript_iros2027/main.tex`](../ideas/idea03_tvscp/manuscript_iros2027/main.tex) | `autoresearch-idea03-conformal-recovery-2026-12-08.html` *(v2.0 4/4 大满贯终版，待 π0.5 完工升 v3.0)* | • **SmolVLA 4/4 离线 0 ms 检测 (`320` 轨)**：均值 **AUROC = `0.9940`**（`Object 1.0000 满分`），**4/4 严守 `FPR ≤ 10%`（均 `4.75%` vs Frame-CP `38.24%`）**；4/4 未见任务 LOTO 均值 **`0.974`**（SAFE `FPR 72–100%` 崩塌）。<br>• **SmolVLA 4/4 在线 Bit-Exact CRN (`n=160`, 未干预 `0/149` 差)**：**`Two-Tier 0ms 74.38% (119/160)`** 暴赢 `Static 59.38% (+15.00 pp, p=0.00054)`、暴赢 `Early-Stop 61.88% (+12.50 pp, p=0.0022)`、省 **`63.8%`** BoN 调用，`Goal` 单挑反超 `1.92× Always-BoN` **`+7.5 pp`**。<br>• **正在 `qianlei-2` 运行**：**`π0.5 (3.3B)` `LIBERO-10` 跨基座全套**（零报错顺利起飞，`Task 00 = 100.0% (8/8)`，预计 `~11:35 CST` 全完）。 | **🔥 强 GO（IROS 2027 & NeurIPS 2027 双料王牌，论文初稿与矢量图已就绪！）** | 累计实耗 **~7.0 卡时（4090 ~¥9.7）**；含 `π0.5` 跨基座总计 ~8.2 卡时（原预算 ¥70–150 仅用 1/8！） |
| **Idea ④ `GeoAnchor-VTTA`**<br>零微调零遗忘视角偏移自适应 | [`SUMMARY.md`](../ideas/idea04_viewtta/SUMMARY.md) | `autoresearch-idea04-viewpoint-tta-2026-12-08.html` *(v2.3 科学止损结题诊断版，8/8 原图无损)* | • **完整沉淀 1,850 eps 核心闭环**（SmolVLA Spatial 1,250 eps 三代演化 + Tent 0%/0% 遗忘）及 **两大决定性反例**：① **`π0.5 Spatial (360 eps)`**：原生 4 档强抗偏 `80.83%`，强加 2D 单应性反跌 **`-20.83 pp (60.0%, p=4.13×10⁻⁵)`**；② **`SmolVLA Object (240 eps)`**：地板亚像素对齐 `0.26–0.61 px` 反致 3D 高物体从 `54.44%` 暴跌 **`-32.22 pp (22.22%, p=1.31×10⁻⁷)`**。<br>• **核心洞见**：实锤「2D 平面单应性对 3D 操作 VLA 的双边界失效定理」，沉淀 3 条 3D 升级候选。 | **⏸️ 科学止损 / 机理诊断结题（不扩 2D 表，释放算力）** | 累计实耗 **~7.16 卡时（4090 ~¥9.9）**；果断取消原 55–95 h 2D 扩表，省下 ¥115–230 |
| **Idea ① `Ada-VFG`**<br>反事实视觉-语言纠偏 | [`SUMMARY.md`](../ideas/idea01_adavfg/SUMMARY.md) | `autoresearch-idea01-vla-cf-adavfg-2026-12-08.html` *(v6.0 结题分析终版，已验收)* | • 990 eps 跨基座实锤三大架构机理（双向 VLM KV 泄漏 `25.5×`、`State:`/RoPE 源码 Bug、Quantile 稀释 `11×`→Tweedie $\hat{x}_1$ `95×` 复原、纯免训练 CFG 流形支撑天花板）。 | **⏸️ 科学止损 / 机理储备线** | 累计实耗 **~3.8 卡时（4090 ~¥5.2）**；已止损 |

---

## 三、VLA 实战工程与科研避坑经验（持续沉淀）

1. **大权重 VLA（≥3B）显存防撞车与单进程常驻铁律**：`π0.5 (3.3B)` 必用 `--vram_gb 28`（严禁 `>=29` 防死锁）+ 单进程常驻连续跑完多配置/多阶段；LeRobot `PI05` 的 `DynamicCache` 迭代返回 3 元组 `(keys, values, sliding_window)`。
2. **每回合隔离 CRN 与自适应几何环境检查**：每回合独立种子隔离保障配对 McNemar 与 0% 遗忘验证；跨套件评测前必须核查场景基准平面（如 `LIBERO-Object` 为地板场景 `cam_z = 0.65 m < 0.92 m`）。
3. **尽早跨基座、跨 3D 场景压力测试 + 果断科学止损**：Idea ①（990 eps）与 Idea ④（1,850 eps）均在消耗 <¥10 成本时通过跨基座 `π0.5 (3.3B)` 与 3D 场景压测快速看清天花板，果断止损把双 RTX 5090 100% 聚焦在 Idea ②（ICML 2027）与 Idea ③（IROS/NeurIPS 2027）两支全线暴杀基线的王牌上！

---

## 四、当前双 RTX 5090 实时在跑（2026-12-09 10:35 CST）

| 节点 | 当前运行任务 | 进度与预计完工 | 完工后即时动作 |
|---|---|---|---|
| **`4090_first_use`** | **Idea ② `d2_smolvla_w10_icml_seal`** (`q1796782767_37197d`, `pid=400032`, `rec-1209-101958-4dd861`) | 跑中（`20 Hz Vanilla 60.0% / TE 63.3% / PI-RTC Task00 0.0% @ 1022ms`），预计 **`~11:18 CST`** 10 组全完 | 拉回 10 份 JSON → 一键重跑 `build_icml_assets.py` → 升级 Idea ② HTML `v2.2` 封箱终版 + 补齐 ICML `main.tex` §5.3 |
| **`qianlei-2`** | **Idea ③ `d3_pi05_l10_full_v2`** (`q1796781290_0ee2a7`, `pid=957159`, `rec-1209-095555-cfbd24`) | 跑中（Stage 1 零报错，`Task 00 = 100.0% (8/8)`），预计 **`~11:35 CST`** 80 轨 + LOTO + 6×40 eps CRN 全完 | 拉回全部 `pi05_l10` JSON → 升级 Idea ③ HTML `v3.0 双基座大满贯终版` + 补齐 IROS/NeurIPS `main.tex` §4.4 |
